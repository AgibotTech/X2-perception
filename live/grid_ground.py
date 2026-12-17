"""地面高度估计：在重力参考系估计地面，保留相对地面障碍高度。"""

from collections import deque

import numpy as np


def quaternion_matrix(x, y, z, w):
    q = np.asarray([x, y, z, w], np.float64)
    if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError("Invalid TF quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        np.float64,
    )


class GroundHeightFilter:
    def __init__(self, minimum=0.15, maximum=1.6, window=5):
        if not 0 <= minimum < maximum or not 1 <= window <= 31:
            raise ValueError("Invalid obstacle height/window")
        self.minimum, self.maximum = minimum, maximum
        self.history = deque(maxlen=window)

    def apply(self, points, rotation, translation):
        xyz = np.stack([points[k] for k in ("x", "y", "z")], axis=-1).astype(np.float64)
        rotation = np.asarray(rotation, np.float64)
        translation = np.asarray(translation, np.float64)
        if (
            rotation.shape != (3, 3)
            or translation.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all()
        ):
            raise ValueError("Invalid grid height transform")
        valid = np.isfinite(xyz).all(axis=1)
        if not valid.any():
            return points[:0], dict(
                ground_z=None,
                ground_raw_z=None,
                ground_removed=0,
                high_removed=0,
                obstacle_points=0,
            )
        # A three-component dot product does not need a BLAS thread pool.
        heights = (
            xyz[:, 0] * rotation[2, 0]
            + xyz[:, 1] * rotation[2, 1]
            + xyz[:, 2] * rotation[2, 2]
            + translation[2]
        )
        raw = float(np.percentile(heights[valid], 10))
        self.history.append(raw)
        ground = float(np.median(self.history))
        above = heights - ground
        keep = valid & (above > self.minimum) & (above <= self.maximum)
        return points[keep], dict(
            ground_z=ground,
            ground_raw_z=raw,
            ground_removed=int((valid & (above <= self.minimum)).sum()),
            high_removed=int((valid & (above > self.maximum)).sum()),
            obstacle_points=int(keep.sum()),
            min_height_above_ground_m=self.minimum,
            max_height_above_ground_m=self.maximum,
            ground_window=len(self.history),
        )
