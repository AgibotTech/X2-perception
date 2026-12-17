"""CPU stereo geometry, point-cloud helpers and bounded frame scheduling.
No ROS, CUDA, camera connection, torch or model initialization on import.
"""

import hashlib
import json
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

RAW_WH = (2048, 1536)
RECT_WH = (1024, 768)
CALIB_SHA = "f661922e7f40988b3b71de2dc0bb5e8fac5af88157d70eaa9618a951de699533"
REPORT_SHA = "127b491d050ab2b1d9261355226d9de34a4ec080471e328c913e380131ad9c37"
RAW_FRAMES = {e: f"open_perception_{e}_raw_optical_frame" for e in ("left", "right")}
RECT_FRAMES = {e: f"open_perception_{e}_rect_optical_frame" for e in ("left", "right")}
VIEW_FRAME = "open_perception_cloud_frame"
GRID_FRAME = "open_perception_grid_frame"
SOURCE_FRAMES = {"left": "stereo_head_front", "right": "stereo_head_front_right"}
# Attach perception frames to the camera TF tree. stereo_head_front uses optical axes
# (x right, y down, z forward), so the anchor link has identity rotation and zero translation.
ANCHOR_FRAME = SOURCE_FRAMES["left"]
POINT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def pinned(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Artifact changed: {path}: {actual} != {expected}")
    return actual


def load_stereo_geometry(path, report_path=None, *, deployment=False):
    """Load fisheye calibration and construct rectification maps.

    Deployment checks the supplied geometry directly. Strict offline mode also
    checks the original calibration provenance and held-out validation report.
    """
    path = Path(path)
    c = json.loads(path.read_text())
    if not deployment:
        path, report_path = Path(path), Path(report_path)
        pinned(path, CALIB_SHA)
        pinned(report_path, REPORT_SHA)
        c, report = json.loads(path.read_text()), json.loads(report_path.read_text())
        train, heldout = set(report["train_ids"]), set(report["heldout_ids"])
        if (
            report["manifest_sha256"]
            != "6eb0ec520cd6fc0c5af963270ef85c5b012a2fee6457c4a9a933d9ff4a6553ec"
            or report["factory_sha256"]
            != "d92cf91960fa4e2e712e1a08f40934f8940c5f646cc755c1f6d23398eb51a408"
            or report["accepted"] != 62
            or len(train) != 46
            or len(heldout) != 16
            or train & heldout
            or report["pose_groups"] < 4
            or report["training_image_regions"] < 5
            or report["training_span_ratio"] < 1.4
        ):
            raise ValueError("Invalid calibration provenance/split")
        new, old = report["comparisons"]["joint_new_KD_RT"], report["comparisons"]["factory"]
        if (
            new["epipolar_rms_px"] >= 0.5
            or new["right_prediction_rms_px"] >= 1
            or new["epipolar_rms_px"] >= old["epipolar_rms_px"]
        ):
            raise ValueError("Candidate failed heldout geometry gates")
    if (
        c["image_size"] != list(RAW_WH)
        or c["model"] != "opencv_fisheye"
        or (not deployment and c.get("production_modified", False))
        or c["convention"] != "right_xyz=R@left_xyz+T; T meters"
    ):
        raise ValueError("Wrong calibration format/convention")
    k = [np.asarray(c[e]["K"], np.float64) for e in ("left", "right")]
    d = [np.asarray(c[e]["D"], np.float64).reshape(4, 1) for e in ("left", "right")]
    for K, D in zip(k, d):
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or not np.isfinite(D).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.array_equal(K[2], [0, 0, 1])
        ):
            raise ValueError("Invalid K/D")
    r, t = np.asarray(c["R"], np.float64), np.asarray(c["T"], np.float64).reshape(3, 1)
    baseline = float(np.linalg.norm(t))
    if (
        r.shape != (3, 3)
        or not np.isfinite(t).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-8)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-8)
        or t[0, 0] >= 0
        or not 0.05 < baseline < 0.08
        or not np.isclose(baseline, c["baseline_m"], atol=1e-10)
    ):
        raise ValueError("Invalid R/T/baseline")
    r1, r2, p1, p2, _ = cv2.fisheye.stereoRectify(
        *[k[0], d[0], k[1], d[1]],
        RAW_WH,
        r,
        t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        newImageSize=RECT_WH,
        balance=0.0,
        fov_scale=0.7,
    )
    fb = float(-p2[0, 3])
    if (
        fb <= 0
        or not np.isclose(fb, p1[0, 0] * baseline, atol=1e-8)
        or not np.allclose(r2 @ r, r1, atol=1e-8)
        or not np.allclose(r2 @ t, [[-baseline], [0], [0]], atol=1e-8)
        or not np.allclose(p1[:, :3], p2[:, :3], atol=1e-8)
    ):
        raise ValueError("Rectification sign/fB mismatch")
    maps = tuple(
        m
        for K, D, R, P in zip(k, d, [r1, r2], [p1, p2])
        for m in cv2.fisheye.initUndistortRectifyMap(K, D, R, P, RECT_WH, cv2.CV_16SC2)
    )
    ones = np.ones((RAW_WH[1], RAW_WH[0]), np.float32)
    masks = [
        cv2.remap(ones, maps[2 * i], maps[2 * i + 1], cv2.INTER_LINEAR) >= 0.999 for i in (0, 1)
    ]
    return dict(
        maps=maps,
        masks=masks,
        fb=fb,
        baseline_m=baseline,
        k=k,
        d=d,
        rotations=[r1, r2],
        projections=[p1, p2],
        R=r,
        T=t,
    )


def nv12_bgr(frame, recorder, expected_wh=RAW_WH):
    w, h = recorder.validate_nv12(frame.meta)
    if (w, h) != expected_wh or len(frame.pixels) != frame.meta["total_size"]:
        raise ValueError("Camera shape/buffer mismatch")
    y, uv = frame.meta["planes"]
    flat = np.frombuffer(frame.pixels, np.uint8)
    yp = flat[y["offset"] : y["offset"] + y["pitch"] * h].reshape(h, y["pitch"])[:, :w]
    uvp = flat[uv["offset"] : uv["offset"] + uv["pitch"] * (h // 2)].reshape(h // 2, uv["pitch"])[
        :, :w
    ]
    return cv2.cvtColorTwoPlane(yp, uvp.reshape(h // 2, w // 2, 2), cv2.COLOR_YUV2BGR_NV12)


def rectify_pair(pair, rect, recorder):
    maps = rect["maps"]
    return tuple(
        cv2.remap(nv12_bgr(f, recorder), maps[2 * i], maps[2 * i + 1], cv2.INTER_LINEAR)
        for i, f in enumerate((pair.left, pair.right))
    )


def support_mask(mask, shape):
    """Right/left support mask resampled nearest to any disparity grid (identity at 1024x768)."""
    m = np.asarray(mask)
    if m.ndim != 2 or not m.size:
        raise ValueError("Invalid support mask")
    if m.shape == tuple(shape):
        return m.astype(bool, copy=False)
    h, w = shape
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def filtered_depth(disparity, rect, near=0.2, far=6.0):
    """Support/range filter on ANY disparity grid; NOT occlusion validation.

    Works on the native 1024x768 map and on a reduced map (e.g. 640x480 straight from a
    scaled engine, before it is upsampled): the support masks are resampled nearest to
    the disparity grid and fB is scaled by W/1024, so disparity is read in its own
    pixel units. At 1024x768 every step below is the pre-existing filter exactly.
    """
    if (
        not isinstance(disparity, np.ndarray)
        or disparity.dtype != np.float32
        or disparity.ndim != 2
        or min(disparity.shape) < 2
    ):
        raise ValueError("Predictor must return a 2-D float32 disparity map, no resizing")
    if not np.isfinite(near) or not np.isfinite(far) or not 0 < near < far:
        raise ValueError("Invalid depth bounds")
    h, w = disparity.shape
    if (h, w) != (288, 640):
        raise ValueError("Cropped input expects 288x640 disparity")
    left_mask, right_mask = (support_mask(m, (480, 640))[192:480, :] for m in rect["masks"])
    fb = float(rect["fb"]) * 0.625
    d = disparity
    valid_disp = np.isfinite(d) & (d > 0.5)
    depth = np.full(d.shape, np.nan, np.float32)
    np.divide(np.float32(fb), d, out=depth, where=valid_disp)
    right_u = np.arange(w, dtype=np.float32)[None, :] - d
    inside = np.isfinite(right_u) & (right_u >= 0) & (right_u < w - 1)
    index = np.floor(np.where(inside, right_u, 0)).astype(np.int32)
    v = np.arange(h)[:, None]
    visible = right_mask[v, index] & right_mask[v, np.minimum(index + 1, w - 1)]
    valid = valid_disp & (depth >= near) & (depth <= far) & left_mask & inside & visible
    depth[~valid] = np.nan
    return depth


def depth_to_points(depth, left_bgr, P1, stride=4):
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("Invalid point stride")
    if depth.ndim != 2 or left_bgr.shape != (*depth.shape, 3):
        raise ValueError("Depth/color shape mismatch")
    p = np.asarray(P1, np.float64)
    if p.shape != (3, 4) or not np.isfinite(p).all() or min(p[0, 0], p[1, 1]) <= 0:
        raise ValueError("Invalid P")
    sample = depth[::stride, ::stride]
    vi, ui = np.nonzero(np.isfinite(sample) & (sample > 0))
    v, u = vi * stride, ui * stride
    z = sample[vi, ui].astype(np.float32)
    data = np.empty(len(z), POINT_DTYPE)
    data["x"] = (u - p[0, 2]) * z / p[0, 0]
    data["y"] = (v - p[1, 2]) * z / p[1, 1]
    data["z"] = z
    color = left_bgr[v, u].astype(np.uint32)
    data["rgb"] = (color[:, 2] << 16) | (color[:, 1] << 8) | color[:, 0]
    return data


def rotation_to_quaternion(r):
    r = np.asarray(r, np.float64)
    if (
        r.shape != (3, 3)
        or not np.isfinite(r).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-8)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-8)
    ):
        raise ValueError("Invalid rotation")
    k = (
        np.array(
            [
                [
                    r[0, 0] - r[1, 1] - r[2, 2],
                    r[0, 1] + r[1, 0],
                    r[0, 2] + r[2, 0],
                    r[2, 1] - r[1, 2],
                ],
                [
                    r[0, 1] + r[1, 0],
                    r[1, 1] - r[0, 0] - r[2, 2],
                    r[1, 2] + r[2, 1],
                    r[0, 2] - r[2, 0],
                ],
                [
                    r[0, 2] + r[2, 0],
                    r[1, 2] + r[2, 1],
                    r[2, 2] - r[0, 0] - r[1, 1],
                    r[1, 0] - r[0, 1],
                ],
                [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
            ]
        )
        / 3
    )
    _, vec = np.linalg.eigh(k)
    q = vec[:, -1]
    return q if q[3] >= 0 else -q


def frame_transforms(rect, anchor=True):
    """TF parent<-child for camera rectification and display frames.

    An optional anchor connects the frames to the source camera. Localization owns map/odom.
    Each child has exactly one parent. Topology:
    source -> raw_left -> {rect_left -> {cloud_view, grid},
    raw_right -> rect_right}.

    Edges are inverted relative to the absolute poses (rect_left and the display frames are the
    leaves now), so their rotations are transposed: p_rect = r1 @ p_raw and p_view = D @ p_rect.
    Translations stay zero - rectification and the display rotation are pure rotations, and the
    stereo baseline lives on the raw_left -> raw_right edge.
    """
    display_from_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.float64)
    r1 = rect["rotations"][0]
    yield RAW_FRAMES["left"], RECT_FRAMES["left"], r1.T, np.zeros(3)
    yield RAW_FRAMES["left"], RAW_FRAMES["right"], rect["R"].T, (-rect["R"].T @ rect["T"]).ravel()
    yield RAW_FRAMES["right"], RECT_FRAMES["right"], rect["rotations"][1].T, np.zeros(3)
    # Same orientation as the view frame; separate child frame so the OccupancyGrid carries its
    # own grid origin. No map/odom claim. Sibling of cloud_view, not a second parent of rect_left.
    yield RECT_FRAMES["left"], VIEW_FRAME, display_from_optical.T, np.zeros(3)
    yield RECT_FRAMES["left"], GRID_FRAME, display_from_optical.T, np.zeros(3)
    if anchor:
        # Connects this tree to the production one so base_link lookups resolve. The raw-left
        # optical frame IS stereo_head_front (identity), so rect_left ends up a sub-degree
        # rotation off the production camera frame.
        yield ANCHOR_FRAME, RAW_FRAMES["left"], np.eye(3), np.zeros(3)


GRID_FREE = np.int8(-1)  # unknown, not "observed empty": a sparse cloud is not negative evidence
GRID_OCCUPIED = np.int8(100)


def build_occupancy_grid(
    points, resolution, x_min, x_max, y_min, y_max, z_min, z_max, *, height_filtered=False
):
    """XorY grid from an optical-frame point cloud; (width, height, origin_xy, int8 data, occupied).

    Optical frame (x right, y down, z forward) -> grid frame (x forward, y left, z up):
    x_g=z, y_g=-x, z_g=-y. Cell (gx, gy) spans [x_min+gx*res, +res) x [y_min+gy*res, +res);
    gx indexes x_g, gy indexes y_g, and OccupancyGrid data is row-major from
    (x_min, y_min) so row=gy, col=gx. Points outside the range are dropped. Occupied
    cells are 100, everything else -1 (unknown); nothing is marked free.
    """
    values = (resolution, x_min, x_max, y_min, y_max, z_min, z_max)
    if any(not np.isfinite(v) for v in values) or not 0 < resolution <= 1.0:
        raise ValueError("Invalid grid resolution/extent")
    if (
        not (x_min < x_max and y_min < y_max and z_min < z_max)
        or x_max - x_min > 100
        or y_max - y_min > 100
    ):
        raise ValueError("Invalid grid extent")
    width = int(np.ceil((x_max - x_min) / resolution))
    height = int(np.ceil((y_max - y_min) / resolution))
    data = np.full((height, width), GRID_FREE, np.int8)
    p = np.asarray(points)
    if p.size:
        if p.dtype != POINT_DTYPE:
            raise ValueError("Points must be the recorded POINT_DTYPE")
        x_g, y_g, z_g = (
            p["z"].astype(np.float64),
            -p["x"].astype(np.float64),
            -p["y"].astype(np.float64),
        )
        height_keep = (
            np.ones(z_g.shape, bool) if height_filtered else ((z_g >= z_min) & (z_g <= z_max))
        )
        keep = (
            np.isfinite(x_g)
            & np.isfinite(y_g)
            & np.isfinite(z_g)
            & height_keep
            & (x_g >= x_min)
            & (x_g < x_max)
            & (y_g >= y_min)
            & (y_g < y_max)
        )
        gx = np.floor((x_g[keep] - x_min) / resolution).astype(np.int64)
        gy = np.floor((y_g[keep] - y_min) / resolution).astype(np.int64)
        inside = (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)
        data[gy[inside], gx[inside]] = GRID_OCCUPIED
    occupied = int(np.count_nonzero(data == GRID_OCCUPIED))
    return width, height, (float(x_min), float(y_min)), data, occupied


def camera_info_fields(rect, eye, raw):
    i = ("left", "right").index(eye)
    p = np.zeros((3, 4))
    p[:, :3] = rect["k"][i]
    return dict(
        width=(RAW_WH if raw else RECT_WH)[0],
        height=(RAW_WH if raw else RECT_WH)[1],
        distortion_model="equidistant" if raw else "plumb_bob",
        d=rect["d"][i].ravel().tolist() if raw else [0.0] * 5,
        k=(rect["k"][i] if raw else rect["projections"][i][:, :3]).ravel().tolist(),
        r=(rect["rotations"][i] if raw else np.eye(3)).ravel().tolist(),
        p=(p if raw else rect["projections"][i]).ravel().tolist(),
    )


@dataclass(frozen=True)
class StereoPair:
    left: object
    right: object
    formed_ns: int
    generation: int = 0

    @property
    def oldest_receipt_ns(self):
        return min(self.left.received_ns, self.right.received_ns)

    @property
    def skew_ms(self):
        return abs(self.left.stamp_ns - self.right.stamp_ns) / 1e6


class LatestStereo:
    """Two short eye queues and one replaceable ready stereo pair."""

    def __init__(
        self,
        tolerance_ms=10.0,
        max_eye_frames=2,
        max_age_seconds=0.5,
        max_frame_bytes=8 * 1024 * 1024,
        clock_ns=time.monotonic_ns,
    ):
        if (
            not np.isfinite(tolerance_ms)
            or tolerance_ms <= 0
            or max_eye_frames < 1
            or not np.isfinite(max_age_seconds)
            or max_age_seconds <= 0
            or max_frame_bytes < 1
        ):
            raise ValueError("Invalid mailbox limits")
        self.tolerance = int(tolerance_ms * 1e6)
        self.max_eye_frames, self.max_frame_bytes = max_eye_frames, max_frame_bytes
        self.max_age_ns, self.clock_ns = int(max_age_seconds * 1e9), clock_ns
        self.cv = threading.Condition()
        self.eyes = {"left": deque(), "right": deque()}
        self.last_stamp = {"left": 0, "right": 0}
        self.latest, self.closed, self.generation = None, False, 0
        self.stats = Counter()

    def _prune(self, now):
        for eye, frames in self.eyes.items():
            while frames and now - frames[0].received_ns >= self.max_age_ns:
                frames.popleft()
                self.stats[eye + "_expired"] += 1
        if self.latest and now - self.latest.oldest_receipt_ns >= self.max_age_ns:
            self.latest = None
            self.stats["ready_pair_expired"] += 1

    def add(self, eye, frame):
        with self.cv:
            if self.closed:
                return False
            if eye not in self.eyes:
                raise ValueError("Unknown eye")
            self.stats[eye + "_received"] += 1
            if frame.stamp_ns <= self.last_stamp[eye] or frame.stamp_ns <= 0:
                self.stats[eye + "_out_of_order"] += 1
                return False
            if len(frame.pixels) > self.max_frame_bytes:
                self.stats[eye + "_oversize"] += 1
                return False
            now = self.clock_ns()
            if frame.received_ns > now:
                self.stats[eye + "_future_receipt"] += 1
                return False
            self.last_stamp[eye] = frame.stamp_ns
            self._prune(now)
            if now - frame.received_ns >= self.max_age_ns:
                self.stats[eye + "_expired"] += 1
                return False
            frames = self.eyes[eye]
            frames.append(frame)
            while len(frames) > self.max_eye_frames:
                frames.popleft()
                self.stats[eye + "_overflow"] += 1
            candidates = [
                (left_frame, right_frame)
                for left_frame in self.eyes["left"]
                for right_frame in self.eyes["right"]
                if abs(left_frame.stamp_ns - right_frame.stamp_ns) <= self.tolerance
            ]
            if candidates:
                left_frame, right_frame = max(
                    candidates,
                    key=lambda p: (
                        min(p[0].stamp_ns, p[1].stamp_ns),
                        -abs(p[0].stamp_ns - p[1].stamp_ns),
                    ),
                )
                for name, selected in [("left", left_frame), ("right", right_frame)]:
                    while self.eyes[name] and self.eyes[name][0].stamp_ns <= selected.stamp_ns:
                        old = self.eyes[name].popleft()
                        if old is not selected:
                            self.stats[name + "_superseded_unpaired"] += 1
                if self.latest is not None:
                    self.stats["ready_pair_overwritten"] += 1
                self.latest = StereoPair(left_frame, right_frame, now, self.generation)
                self.stats["pairs_formed"] += 1
                skew_ns = abs(left_frame.stamp_ns - right_frame.stamp_ns)
                self.stats["pair_skew_sum_ns"] += skew_ns
                self.stats["pair_skew_max_ns"] = max(self.stats["pair_skew_max_ns"], skew_ns)
                for bound in (250000, 500000, 1000000, 2000000, 5000000, 10000000):
                    if skew_ns <= bound:
                        self.stats[f"pair_skew_le_{bound}ns"] += 1
                if skew_ns > 1000000:
                    self.stats["pairs_skew_gt_1ms"] += 1
                self.cv.notify_all()
            return True

    def take(self, timeout_seconds):
        end = time.monotonic() + timeout_seconds
        with self.cv:
            while not self.closed:
                self._prune(self.clock_ns())
                if self.latest is not None:
                    result, self.latest = self.latest, None
                    self.stats["pairs_taken"] += 1
                    return result
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return None
                self.cv.wait(min(remaining, 0.1))
            return None

    def is_current_generation(self, pair):
        with self.cv:
            return not self.closed and pair.generation == self.generation

    def reset_stream(self, eye):
        with self.cv:
            self.generation += 1
            for frames in self.eyes.values():
                frames.clear()
            self.latest = None
            self.last_stamp[eye] = 0
            self.stats[eye + "_stream_reset"] += 1
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.latest = None
            for frames in self.eyes.values():
                frames.clear()
            self.cv.notify_all()

    def status(self):
        with self.cv:
            self._prune(self.clock_ns())
            return dict(
                self.stats,
                left_buffered=len(self.eyes["left"]),
                right_buffered=len(self.eyes["right"]),
                ready_pairs=int(self.latest is not None),
            )


class LatestValue:
    """Single replaceable slot for an independent slow preview worker."""

    def __init__(self):
        self.cv = threading.Condition()
        self.value = None
        self.closed = False
        self.overwritten = 0

    def put(self, value):
        with self.cv:
            if self.closed:
                return
            if self.value is not None:
                self.overwritten += 1
            self.value = value
            self.cv.notify_all()

    def take(self, timeout=1.0):
        with self.cv:
            self.cv.wait_for(lambda: self.value is not None or self.closed, timeout)
            value, self.value = self.value, None
            return value

    def close(self):
        with self.cv:
            self.closed = True
            self.value = None
            self.cv.notify_all()
