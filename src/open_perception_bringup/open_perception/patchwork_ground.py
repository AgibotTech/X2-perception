"""Patchwork++ CPU segmentation and conservative connected-ground map adapter."""

import ctypes
import os
from pathlib import Path
import time
import weakref

import cv2
import numpy as np

from open_perception.local_ground import GroundSurface


class PatchworkGround:
    def __init__(self, sensor_height=1.17, geometry_backend="cpu"):
        self.geometry_backend = geometry_backend
        self.library = ctypes.CDLL(str(Path(__file__).with_name("libffs_ground.so")))
        lib = self.library
        # Small 80x80 terrain filters should not start a CPU-wide OpenCV pool.
        # Configure the native OpenCV dependency, which can differ from Python cv2.
        threads = int(os.environ.get("FFS_GROUND_THREADS", "0"))
        if not 0 <= threads <= 8:
            raise ValueError("FFS_GROUND_THREADS must be between 0 and 8")
        if threads:
            lib.cvSetNumThreads.argtypes = [ctypes.c_int]
            lib.cvSetNumThreads.restype = None
            lib.cvSetNumThreads(threads)
        lib.ffs_ground_create.argtypes = [ctypes.c_double]
        lib.ffs_ground_create.restype = ctypes.c_void_p
        lib.ffs_ground_destroy.argtypes = [ctypes.c_void_p]
        lib.ffs_ground_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.ffs_ground_run.restype = ctypes.c_int
        lib.ffs_ground_estimate.argtypes = (
            [ctypes.c_void_p] * 3
            + [ctypes.c_int] * 2
            + [ctypes.c_void_p]
            + [ctypes.c_double] * 4
            + [ctypes.c_void_p] * 5
            + [ctypes.c_int]
        )
        lib.ffs_ground_estimate.restype = ctypes.c_int
        self.handle = lib.ffs_ground_create(sensor_height)
        if not self.handle:
            raise RuntimeError("Cannot initialize Patchwork++ ground runtime")
        self._finalizer = weakref.finalize(self, lib.ffs_ground_destroy, self.handle)

    def labels(self, xyz):
        xyz = np.ascontiguousarray(xyz, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Expected finite N x 3 camera-relative gravity-aligned XYZ")
        labels = np.full(len(xyz), -1, np.int8)
        elapsed = ctypes.c_double()
        status = self.library.ffs_ground_run(
            self.handle, xyz.ctypes.data, len(xyz), labels.ctypes.data, ctypes.byref(elapsed)
        )
        if status:
            raise RuntimeError(f"Patchwork++ ground runtime failed: {status}")
        return labels, elapsed.value

    def estimate(self, points, geometry, center, camera_translation, config):
        start = time.perf_counter()
        points = np.ascontiguousarray(points, np.float32)
        translation = np.ascontiguousarray(camera_translation, np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or translation.shape != (3,):
            raise ValueError("Expected N x 3 points and a three-element camera translation")
        if not np.isfinite(translation).all():
            raise ValueError("Camera translation must be finite")
        i, j = geometry.world_to_grid(points[:, 0], points[:, 1], center)
        n = geometry.size
        if ((i >= 0) & (i < n) & (j >= 0) & (j < n)).all():
            keys = np.ascontiguousarray(i * n + j, np.int32)
            output = np.empty((5, n, n), np.float32)
            state, raw = np.empty((2, n, n), np.int8)
            counts = np.empty(3, np.int32)
            elapsed = ctypes.c_double()
            status = self.library.ffs_ground_estimate(
                self.handle,
                points.ctypes.data,
                keys.ctypes.data,
                len(points),
                n,
                translation.ctypes.data,
                geometry.resolution,
                config.extrapolation_m,
                config.max_slope_deg,
                config.max_roughness_m,
                output.ctypes.data,
                state.ctypes.data,
                raw.ctypes.data,
                counts.ctypes.data,
                ctypes.byref(elapsed),
                int(self.geometry_backend == "cuda"),
            )
            if status:
                raise RuntimeError(f"Native ground estimate failed: {status}")
            surface = PatchworkSurface.__new__(PatchworkSurface)
            surface.geometry, surface.center, surface.config = geometry, center, config
            surface.height, surface.confidence, surface.slope, surface.roughness, surface.step = (
                output
            )
            surface.state, surface.raw_class = state, raw
            surface.native_ms = elapsed.value
            surface.label_counts = dict(zip(("ground", "nonground", "unknown"), map(int, counts)))
            surface.total_ms = (time.perf_counter() - start) * 1000
            return surface
        labels, native_ms = self.labels(points - np.asarray(camera_translation, np.float32))
        surface = PatchworkSurface(geometry, center, config)
        surface.geometry_backend = self.geometry_backend
        surface.populate(points, labels)
        surface.native_ms = native_ms
        surface.total_ms = (time.perf_counter() - start) * 1000
        surface.label_counts = {
            name: int((labels == code).sum())
            for name, code in [("ground", 0), ("nonground", 1), ("unknown", -1)]
        }
        return surface


def local_geometry(height, resolution):
    """Fixed 5x5 masked least-squares plane; all work is vectorized over the grid."""
    valid = np.isfinite(height).astype(np.float64)
    z = np.nan_to_num(height, nan=0).astype(np.float64)
    dx, dy = np.meshgrid(
        np.arange(-2, 3) * resolution, np.arange(-2, 3) * resolution, indexing="ij"
    )
    ones = np.ones((5, 5), np.float64)

    def filt(values, kernel):
        return cv2.filter2D(values, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    count = filt(valid, ones)
    safe = np.maximum(count, 1)
    sx, sy, sz = filt(valid, dx), filt(valid, dy), filt(z, ones)
    xx = filt(valid, dx * dx) - sx * sx / safe
    yy = filt(valid, dy * dy) - sy * sy / safe
    xy = filt(valid, dx * dy) - sx * sy / safe
    xz, yz = filt(z, dx) - sx * sz / safe, filt(z, dy) - sy * sz / safe
    det = xx * yy - xy * xy
    supported = (count >= 6) & (det > 1e-8)
    denom = np.where(supported, det, 1)
    ax, ay = (xz * yy - yz * xy) / denom, (yz * xx - xz * xy) / denom
    variance = (filt(z * z, ones) - sz * sz / safe - ax * xz - ay * yz) / safe
    slope = np.where(supported, np.degrees(np.arctan(np.hypot(ax, ay))), np.nan)
    roughness = np.where(supported, np.sqrt(np.maximum(variance, 0)), np.nan)
    return slope.astype(np.float32), roughness.astype(np.float32)


class PatchworkSurface(GroundSurface):
    def __init__(self, geometry, center, config):
        super().__init__(geometry, center, config)
        self.state = np.full(self.height.shape, -1, np.int8)
        self.raw_class = np.full(self.height.shape, -1, np.int8)

    def populate(self, points, labels):
        if not len(points):
            return
        i, j, inside = self.indices(points)
        points = np.ascontiguousarray(points[inside], np.float32)
        labels = np.ascontiguousarray(labels[inside], np.int8)
        keys = np.ascontiguousarray(i[inside] * self.geometry.size + j[inside], np.int32)
        output = np.empty((5, self.geometry.size, self.geometry.size), np.float32)
        library = _surface_library()
        function = (
            library.ffs_ground_surface_cuda
            if getattr(self, "geometry_backend", "cpu") == "cuda"
            else library.ffs_ground_surface
        )
        status = function(
            points.ctypes.data,
            labels.ctypes.data,
            keys.ctypes.data,
            len(points),
            self.geometry.size,
            self.geometry.resolution,
            self.config.extrapolation_m,
            self.config.max_slope_deg,
            self.config.max_roughness_m,
            output.ctypes.data,
            self.state.ctypes.data,
            self.raw_class.ctypes.data,
        )
        if status:
            raise RuntimeError(f"Native ground surface failed: {status}")
        self.height, self.confidence, self.slope, self.roughness, self.step = output

    def populate_reference(self, points, labels):
        if not len(points):
            return
        i, j, inside = self.indices(points)
        p, labels, i, j = points[inside], labels[inside], i[inside], j[inside]
        if not len(p):
            return
        n = self.geometry.size
        keys = i.astype(np.int64) * n + j
        ground = labels == 0
        if ground.any():
            gkeys, gz = keys[ground], p[ground, 2]
            order = np.lexsort((gz, gkeys))
            unique, first, counts = np.unique(gkeys[order], return_index=True, return_counts=True)
            chosen = order[first + np.floor((counts - 1) * 0.2).astype(int)]
            gi, gj = unique // n, unique % n
            self.height[gi, gj] = gz[chosen]
            self.confidence[gi, gj] = 1
        self.slope, self.roughness = local_geometry(self.height, self.geometry.resolution)
        self.step[self.confidence >= 1] = 0
        observed = self.confidence >= 1
        # Bounded nearest observed reference, used only for height clipping and
        # obstacles. It cannot certify unobserved cells as free.
        if observed.any():
            # One native distance-transform call replaces ~80 Python/NumPy
            # shifts, which suffered repeated GIL contention in the live node.
            _, nearest = cv2.distanceTransformWithLabels(
                (~observed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            source_i, source_j = np.nonzero(observed)
            selected = np.maximum(nearest - 1, 0)
            ii, jj = np.indices(observed.shape)
            distance_sq = (ii - source_i[selected]) ** 2 + (jj - source_j[selected]) ** 2
            # Verify actual Euclidean distance, independent of chamfer accuracy.
            radius = self.config.extrapolation_m / self.geometry.resolution
            use = ~observed & (nearest > 0) & (distance_sq <= radius * radius)
            self.height[use] = self.height[source_i[selected[use]], source_j[selected[use]]]
            self.confidence[use] = 0.5
        # A cell with an unknown top surface must stay unknown even when a lower
        # point in that cell was ground. This matches fusion's highest-point rule.
        order = np.lexsort((p[:, 2], keys))
        unique, first = np.unique(keys[order], return_index=True)
        last = np.r_[first[1:] - 1, len(order) - 1]
        top = order[last]
        ci, cj = unique // n, unique % n
        top_labels, z = labels[top], p[top, 2]
        ref = self.height[ci, cj]
        bad = (self.slope[ci, cj] > self.config.max_slope_deg) | (
            self.roughness[ci, cj] > self.config.max_roughness_m
        )
        free = (top_labels == 0) & observed[ci, cj] & np.isfinite(self.slope[ci, cj]) & ~bad
        blocked = (top_labels == 1) | ((top_labels == 0) & bad)
        self.raw_class[ci, cj] = top_labels
        self.state[ci[free], cj[free]] = 0
        self.state[ci[blocked], cj[blocked]] = 1

    def classify_cells(self, i, j, z, obstacle_height):
        result = self.state[i, j].copy()
        ref = self.height[i, j]
        # Recheck heights because fusion may have cropped the highest raw point.
        known = np.isfinite(ref)
        residual = np.asarray(z) - ref
        uncertain = (
            (self.raw_class[i, j] == 1)
            & known
            & (residual <= obstacle_height)
            & (residual >= -self.config.max_step_m)
        )
        result[uncertain] = -1
        result[(result == 0) & known & (np.abs(np.asarray(z) - ref) > 0.08)] = -1
        return result


_SURFACE_LIBRARY = None


def _surface_library():
    global _SURFACE_LIBRARY
    if _SURFACE_LIBRARY is None:
        lib = ctypes.CDLL(str(Path(__file__).with_name("libffs_ground.so")))
        lib.ffs_ground_surface.argtypes = (
            [ctypes.c_void_p] * 3
            + [ctypes.c_int] * 2
            + [ctypes.c_double] * 4
            + [ctypes.c_void_p] * 3
        )
        lib.ffs_ground_surface.restype = ctypes.c_int
        lib.ffs_ground_surface_cuda.argtypes = lib.ffs_ground_surface.argtypes
        lib.ffs_ground_surface_cuda.restype = ctypes.c_int
        _SURFACE_LIBRARY = lib
    return _SURFACE_LIBRARY
