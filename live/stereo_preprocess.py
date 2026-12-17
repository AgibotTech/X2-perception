"""CPU reference preprocessing and optional temporal filtering.

The deployed 640x288 path performs resizing and depth filtering in CUDA and has
no temporal blend by default. These CPU implementations support reference checks
and compatibility paths:

* TemporalPrefilter blends the previous original frame after optical-flow
  alignment. Flow consistency, photometric error and support masks gate the blend.
* AreaScaler downsamples rectified 1024x768 images. Its optional up_disparity
  method belongs to the CPU path; the live GPU path keeps 640x288 disparity.
* depth_edge_filter rejects depth discontinuities, optionally only when the
  candidate is isolated on the stride-4 grid.
"""

import time

import cv2
import numpy as np

NATIVE_WH = (1024, 768)
FLOW = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
FB_MAX_PX = 0.75
PHOTOMETRIC_MAX = 12.0
FLOW_MAX_PX = 20.0
PREVIOUS_WEIGHT = 0.5
SUPPORTED_SCALES = (1.0, 0.625)
EDGE_KERNELS = (3, 5)


def _remap(x, mx, my):
    return cv2.remap(x, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def flow_blend(previous, current, support):
    """Blend float32 HxWx3 images in [0, 255]; return image and accepted mask."""
    pg = cv2.cvtColor(previous.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(current.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    # at each current pixel: where it was in previous
    backward = cv2.calcOpticalFlowFarneback(cg, pg, None, **FLOW)
    forward = cv2.calcOpticalFlowFarneback(pg, cg, None, **FLOW)
    yy, xx = np.indices(cg.shape, dtype=np.float32)
    mx, my = xx + backward[:, :, 0], yy + backward[:, :, 1]
    inside = (
        (mx >= 0)
        & (mx < cg.shape[1] - 1)
        & (my >= 0)
        & (my < cg.shape[0] - 1)
        & np.isfinite(backward).all(2)
    )
    warped, sampled_forward = _remap(previous, mx, my), _remap(forward, mx, my)
    fb = np.linalg.norm(backward + sampled_forward, axis=2)
    photometric = np.abs(warped - current).mean(2)
    previous_support = _remap(support.astype(np.float32), mx, my) >= 0.9999
    valid = (
        inside
        & support
        & previous_support
        & (fb <= FB_MAX_PX)
        & (photometric <= PHOTOMETRIC_MAX)
        & (np.linalg.norm(backward, axis=2) <= FLOW_MAX_PX)
    )
    filtered = current.copy()
    filtered[valid] = (1.0 - PREVIOUS_WEIGHT) * current[valid] + PREVIOUS_WEIGHT * warped[valid]
    return filtered, valid


class TemporalPrefilter:
    """Keep the previous original frame pair and timestamp for temporal filtering."""

    def __init__(self, supports, max_gap_ns=100_000_000):
        self.supports = {e: np.asarray(supports[e], bool) for e in ("left", "right")}
        for m in self.supports.values():
            if m.shape != (NATIVE_WH[1], NATIVE_WH[0]):
                raise ValueError("Support masks must be 768x1024")
        if max_gap_ns <= 0:
            raise ValueError("max_gap_ns must be positive")
        self.max_gap_ns, self.previous = int(max_gap_ns), None
        self.counts = {
            "applied": 0,
            "passthrough_first": 0,
            "passthrough_gap": 0,
            "passthrough_order": 0,
        }
        self.accepted_fraction_sum = 0.0

    def reset(self):
        self.previous = None

    def apply(self, stamp_ns, left, right):
        """Filter read-only uint8 BGR [768, 1024, 3] images; return images and metrics.

        Passthrough returns the same array objects without copying.
        """
        start = time.monotonic_ns()
        for image in (left, right):
            if image.dtype != np.uint8 or image.shape != (NATIVE_WH[1], NATIVE_WH[0], 3):
                raise ValueError("Expected uint8 BGR [768,1024,3]")
        current = {"left": left.astype(np.float32), "right": right.astype(np.float32)}
        previous, self.previous = self.previous, (int(stamp_ns), current)
        reason = None
        if previous is None:
            reason = "passthrough_first"
        elif int(stamp_ns) <= previous[0]:
            reason = "passthrough_order"
        elif int(stamp_ns) - previous[0] > self.max_gap_ns:
            reason = "passthrough_gap"
        if reason is not None:
            self.counts[reason] += 1
            return (
                left,
                right,
                dict(prefilter=reason, prefilter_ms=(time.monotonic_ns() - start) / 1e6),
            )
        out, fractions = {}, []
        for eye in ("left", "right"):
            filtered, valid = flow_blend(previous[1][eye], current[eye], self.supports[eye])
            out[eye] = np.ascontiguousarray(np.clip(np.rint(filtered), 0, 255).astype(np.uint8))
            support_pixels = max(1, int(self.supports[eye].sum()))
            fractions.append(float(valid.sum()) / support_pixels)
        out["left"].setflags(write=False)
        out["right"].setflags(write=False)
        self.counts["applied"] += 1
        self.accepted_fraction_sum += float(np.mean(fractions))
        return (
            out["left"],
            out["right"],
            dict(
                prefilter="applied",
                prefilter_accepted_fraction=float(np.mean(fractions)),
                prefilter_gap_ms=(int(stamp_ns) - previous[0]) / 1e6,
                prefilter_ms=(time.monotonic_ns() - start) / 1e6,
            ),
        )

    def status(self):
        applied = self.counts["applied"]
        return dict(
            self.counts,
            mean_accepted_fraction=self.accepted_fraction_sum / applied if applied else None,
            max_gap_ms=self.max_gap_ns / 1e6,
        )


class AreaScaler:
    """Downscale both eyes with INTER_AREA; map low-resolution disparity back to the native grid."""

    def __init__(self, scale):
        if scale not in SUPPORTED_SCALES:
            raise ValueError(f"Unsupported input scale {scale}; tested scales: {SUPPORTED_SCALES}")
        self.scale = float(scale)
        self.size = (round(NATIVE_WH[0] * scale), round(NATIVE_WH[1] * scale))
        if (
            self.size[0] % 32
            or self.size[1] % 32
            or self.size[0] / NATIVE_WH[0] != self.size[1] / NATIVE_WH[1]
        ):
            raise ValueError(
                "Scaled size must be divisible by 32 with equal x/y scale (no "
                "padding, no anisotropy)"
            )
        self.scale_x = self.size[0] / NATIVE_WH[0]

    def down(self, image):
        if image.dtype != np.uint8 or image.shape != (NATIVE_WH[1], NATIVE_WH[0], 3):
            raise ValueError("Expected uint8 BGR [768,1024,3]")
        out = np.ascontiguousarray(cv2.resize(image, self.size, interpolation=cv2.INTER_AREA))
        out.setflags(write=False)
        return out

    def up_disparity(self, disparity):
        if (
            not isinstance(disparity, np.ndarray)
            or disparity.dtype != np.float32
            or disparity.shape != (self.size[1], self.size[0])
        ):
            raise ValueError(
                f"Predictor must return float32 disparity [{self.size[1]},{self.size[0]}]"
            )
        # NEAREST: only values the model produced; never an interpolated disparity between two
        # surfaces.
        out = cv2.resize(
            (disparity / self.scale_x).astype(np.float32),
            NATIVE_WH,
            interpolation=cv2.INTER_NEAREST,
        )
        return np.ascontiguousarray(out, dtype=np.float32)


def depth_edge_filter(depth, k=3, tau=0.05, isolated_only=False):
    """Filter supported float32 depth grids in metres; NaN marks invalid pixels.

    Return the filtered depth and removed count. A valid pixel is flagged when
    the valid-depth span of its kxk window exceeds tau * depth. In isolated-only
    mode it must also have at most one consistent neighbour on the stride-4 grid,
    with depth agreement within 0.05 * depth + 0.03 metres.
    """
    if (
        not isinstance(depth, np.ndarray)
        or depth.dtype != np.float32
        or depth.shape not in ((768, 1024), (480, 640), (288, 640))
    ):
        raise ValueError("Expected float32 depth [768,1024], [480,640] or cropped [288,640]")
    if k not in EDGE_KERNELS or not 0 < tau <= 0.5:
        raise ValueError(f"k must be one of {EDGE_KERNELS} and 0 < tau <= 0.5")
    valid = np.isfinite(depth)
    kernel = np.ones((k, k), np.uint8)
    high = cv2.dilate(np.where(valid, depth, 0).astype(np.float32), kernel)
    low = cv2.erode(np.where(valid, depth, 1e6).astype(np.float32), kernel)
    if isolated_only:
        # On the stride-4 grid: a flagged pixel is alone when <=1 of its 8 neighbours agrees within
        # 0.05z+0.03 m.
        # (Reuses the depth grid itself at stride 4 - matching what depth_to_points will emit.)
        zs = depth[::4, ::4]
        pad = np.pad(zs, 1, constant_values=np.nan)
        cnt = np.zeros(zs.shape, np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = pad[1 + dy : 1 + dy + zs.shape[0], 1 + dx : 1 + dx + zs.shape[1]]
                cnt += np.isfinite(nb) & (np.abs(nb - zs) <= 0.05 * zs + 0.03)
        # Only stride-4 pixels can be removed. Keep morphology on the full grid
        # (its neighbourhood is unchanged), but evaluate the deletion mask there only.
        flagged = np.isfinite(zs) & (cnt <= 1) & ((high[::4, ::4] - low[::4, ::4]) > tau * zs)
        out = depth.copy(order="C")
        out[::4, ::4][flagged] = np.float32(np.nan)
    else:
        flagged = valid & ((high - low) > tau * depth)
        out = depth.copy(order="C")
        out[flagged] = np.float32(np.nan)
    return out, int(flagged.sum())
