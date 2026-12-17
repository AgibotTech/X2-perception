"""CUDA aggregation/fusion and wire-array packing for uniformly processed points."""

import ctypes
import os
from pathlib import Path
import weakref

import numpy as np


class CudaMap:
    def __init__(self):
        lib = ctypes.CDLL(str(Path(__file__).with_name("libffs_map_cuda.so")))
        lib.ffs_cuda_map_create.restype = ctypes.c_void_p
        lib.ffs_cuda_map_destroy.argtypes = [ctypes.c_void_p]
        lib.ffs_cuda_map_update.argtypes = (
            [ctypes.c_void_p] * 5
            + [ctypes.c_int] * 2
            + [ctypes.c_double] * 3
            + [ctypes.c_float] * 4
            + [ctypes.c_double]
            + [ctypes.c_void_p] * 2
        )
        lib.ffs_cuda_map_update.restype = ctypes.c_int
        lib.ffs_cuda_map_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.ffs_cuda_map_state.restype = ctypes.c_void_p
        self.library = lib
        self.handle = lib.ffs_cuda_map_create()
        if not self.handle:
            raise RuntimeError("Cannot initialize CUDA map runtime")
        self._finalizer = weakref.finalize(self, lib.ffs_cuda_map_destroy, self.handle)

    def shared_state(self, n):
        """Canonical persistent state, shared by NumPy and the integrated GPU."""
        if os.environ.get("FFS_MAP_SHARED") != "1":
            return None
        result = []
        for plane in range(7):
            pointer = self.library.ffs_cuda_map_state(self.handle, n, plane)
            if not pointer:
                raise RuntimeError("Cannot allocate persistent shared map state")
            dtype = ctypes.c_float if plane < 4 else ctypes.c_double
            backing = (dtype * (n * n)).from_address(pointer)
            # A retained NumPy view must keep the native allocation alive too.
            backing._runtime = self
            result.append(np.ctypeslib.as_array(backing).reshape(n, n))
        return result

    def update(
        self,
        fusion,
        points,
        model,
        dynamic,
        stamp,
        confidence,
        measurement_variance,
        max_height,
        ground_z=None,
    ):
        if dynamic is not None and np.shape(dynamic) != (len(points),):
            raise ValueError("dynamic length must match the point count")
        if dynamic is not None and np.any(dynamic):
            raise ValueError(
                "CUDA map uses uniform obstacle processing; dynamic separation is unsupported"
            )
        n = fusion.geometry.size
        if n > 512:
            raise ValueError("CUDA map supports at most 512 x 512 cells")
        points = np.asarray(points, np.float32).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        i, j = fusion.geometry.world_to_grid(points[:, 0], points[:, 1], fusion.center)
        inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        points, i, j = points[inside], i[inside], j[inside]
        if model is None:
            if ground_z is None and len(points):
                ground_z = float(np.percentile(points[:, 2], 10.0))
            reference = np.full(
                (n, n),
                np.nan if ground_z is None else ground_z + fusion.obstacle_height,
                np.float32,
            )
            support = np.ones((n, n), np.float32)
            state = np.zeros((n, n), np.float32)
            raw = np.full((n, n), -3, np.float32)
            max_step = 0.0
        else:
            reference, support = model.height, model.confidence
            max_step = model.config.max_step_m
            if hasattr(model, "raw_class"):
                state, raw = model.state.astype(np.float32), model.raw_class.astype(np.float32)
            else:
                bad = (
                    (model.slope > model.config.max_slope_deg)
                    | (model.roughness > model.config.max_roughness_m)
                    | (model.step > max_step)
                )
                state = np.where(bad, -1.0, max(model.config.fit_tolerance_m * 2, 0.06)).astype(
                    np.float32
                )
                raw = np.full((n, n), -2, np.float32)
        if max_height is not None:
            if model is None:
                keep = (
                    np.ones(len(points), bool)
                    if ground_z is None
                    else (points[:, 2] <= ground_z + float(max_height))
                )
            else:
                ref = reference[i, j]
                keep = ~np.isfinite(ref) | (points[:, 2] <= ref + float(max_height))
            points, i, j = points[keep], i[keep], j[keep]
        keys = np.ascontiguousarray(i * n + j, np.int32)
        self.last_point_count = len(points)
        heights = np.ascontiguousarray(points[:, 2], np.float32)
        planes = (
            fusion.elevation,
            fusion.variance,
            fusion.semantic_score,
            fusion.freespace_score,
            reference,
            support,
            state,
            raw,
        )
        layers = (ctypes.c_void_p * 8)(*(a.ctypes.data for a in planes))
        history = (ctypes.c_void_p * 3)(
            *(a.ctypes.data for a in (fusion.last_seen, fusion.position_x, fusion.position_y))
        )
        snapshot = np.empty((8, n, n), np.float32)
        occupancy = np.empty(n * n, np.int8)
        confidence = float(np.clip(confidence, 1e-3, 1.0))
        status = self.library.ffs_cuda_map_update(
            self.handle,
            layers,
            history,
            heights.ctypes.data,
            keys.ctypes.data,
            len(heights),
            n,
            fusion.geometry.resolution,
            *fusion.center,
            fusion.obstacle_height,
            max_step,
            confidence,
            measurement_variance / confidence,
            float("nan") if stamp is None else float(stamp),
            snapshot.ctypes.data,
            occupancy.ctypes.data,
        )
        if status:
            raise RuntimeError(f"CUDA map update failed: {status}")
        fusion.terrain = {} if model is None else model.layers()
        fusion._cuda_snapshot = snapshot, occupancy
