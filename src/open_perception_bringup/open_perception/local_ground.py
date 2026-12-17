"""Connected local ground planes, without a global horizontal-height fallback.

All coordinates are in the gravity-aligned map/odom frame. This is a geometric
ground estimate, not proof of traversability. Unsupported space stays unknown.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GroundConfig:
    patch_size_m: float = 0.5
    fit_tolerance_m: float = 0.04
    min_cells: int = 6
    seed_radius_m: float = 2.0
    connect_height_m: float = 0.10
    extrapolation_m: float = 0.5
    max_fit_slope_deg: float = 60.0
    max_slope_deg: float = 15.0
    max_step_m: float = 0.15
    max_roughness_m: float = 0.05

    def __post_init__(self):
        values = [getattr(self, k) for k in self.__dataclass_fields__]
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in values):
            raise ValueError("ground parameters must be finite and positive")
        if self.min_cells < 6 or int(self.min_cells) != self.min_cells:
            raise ValueError("ground_min_cells must be an integer >= 6")
        if not self.max_slope_deg < self.max_fit_slope_deg < 80.0:
            raise ValueError("ground slope limits require 0 < travel < fit < 80 degrees")
        if self.patch_size_m > 2.0 or self.extrapolation_m > self.patch_size_m:
            raise ValueError("ground extrapolation must not exceed patch size (<= 2 m)")


class GroundSurface:
    """One frame's terrain reference, queried by both points and map cells."""

    def __init__(self, geometry, center, config):
        self.geometry, self.center, self.config = geometry, center, config
        shape = (geometry.size, geometry.size)
        self.height = np.full(shape, np.nan, np.float32)
        self.slope = np.full(shape, np.nan, np.float32)
        self.roughness = np.full(shape, np.nan, np.float32)
        self.step = np.full(shape, np.nan, np.float32)
        # 1: locally observed ground; .5: nearby extrapolation, obstacle-only.
        self.confidence = np.zeros(shape, np.float32)

    def indices(self, points):
        i, j = self.geometry.world_to_grid(points[:, 0], points[:, 1], self.center)
        n = self.geometry.size
        return i, j, (i >= 0) & (i < n) & (j >= 0) & (j < n)

    def reference(self, points):
        i, j, inside = self.indices(points)
        z = np.full(len(points), np.nan, np.float32)
        z[inside] = self.height[i[inside], j[inside]]
        return z, inside

    def classify_cells(self, i, j, z, obstacle_height):
        """Return -1 unknown, 0 free, 1 blocked. No unsupported free labels."""
        cfg = self.config
        ground = self.height[i, j]
        confidence = self.confidence[i, j]
        residual = np.asarray(z) - ground
        supported = np.isfinite(ground) & (confidence > 0)
        terrain_bad = (
            (self.slope[i, j] > cfg.max_slope_deg)
            | (self.roughness[i, j] > cfg.max_roughness_m)
            | (self.step[i, j] > cfg.max_step_m)
        )
        state = np.full(np.shape(z), -1, np.int8)
        # A large negative deviation is a possible drop, never free ground.
        blocked = supported & (
            (residual > obstacle_height) | (residual < -cfg.max_step_m) | terrain_bad
        )
        # Extrapolated planes can detect a protrusion but cannot certify free.
        free = (
            supported
            & (confidence >= 1.0)
            & ~terrain_bad
            & (np.abs(residual) <= max(cfg.fit_tolerance_m * 2, 0.06))
        )
        state[free] = 0
        state[blocked] = 1
        return state

    def classify(self, points, obstacle_height):
        i, j, inside = self.indices(points)
        state = np.full(len(points), -1, np.int8)
        state[inside] = self.classify_cells(
            i[inside], j[inside], points[inside, 2], obstacle_height
        )
        return state

    def layers(self):
        return {
            "ground_elevation": self.height.copy(),
            "ground_slope": self.slope.copy(),
            "ground_roughness": self.roughness.copy(),
            "ground_step": self.step.copy(),
            "ground_confidence": self.confidence.copy(),
        }


def _fit_plane(points, cfg):
    """Bounded deterministic RANSAC on one lower-envelope sample per map cell."""
    if len(points) < cfg.min_cells:
        return None
    origin = points[:, :2].mean(axis=0)
    xy = points[:, :2] - origin
    # Reject wall-like support concentrated along a line.
    if np.linalg.eigvalsh(xy.T @ xy / len(xy))[0] < 0.0025:
        return None
    design = np.column_stack((xy, np.ones(len(xy))))
    z = points[:, 2]
    rng = np.random.default_rng(17)
    # Batch the small solves instead of dispatching dozens of Python/linalg calls.
    sample = rng.integers(0, len(points), size=(32, 3))
    matrices = design[sample]
    nondegenerate = np.abs(np.linalg.det(matrices)) >= 1e-5
    sample, matrices = sample[nondegenerate], matrices[nondegenerate]
    if not len(sample):
        return None
    coefficients = np.linalg.solve(matrices, z[sample][..., None])[..., 0]
    slopes = np.degrees(np.arctan(np.linalg.norm(coefficients[:, :2], axis=1)))
    coefficients = coefficients[slopes <= cfg.max_fit_slope_deg]
    if not len(coefficients):
        return None
    masks = np.abs(z[:, None] - design @ coefficients.T) <= cfg.fit_tolerance_m
    counts = masks.sum(axis=0)
    # Prefer the lower plane only when consensus sizes are identical.
    best = np.lexsort((coefficients[:, 2], -counts))[0]
    if counts[best] < max(cfg.min_cells, math.ceil(len(points) * 0.55)):
        return None
    inliers = masks[:, best]
    for _ in range(2):
        if inliers.sum() < cfg.min_cells:
            return None
        support_xy = xy[inliers] - xy[inliers].mean(axis=0)
        if np.linalg.eigvalsh(support_xy.T @ support_xy / inliers.sum())[0] < 0.001:
            return None
        coef = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)[0]
        residual = z - design @ coef
        inliers = np.abs(residual) <= cfg.fit_tolerance_m
    if inliers.sum() < max(cfg.min_cells, math.ceil(len(points) * 0.55)):
        return None
    slope = float(np.degrees(np.arctan(np.linalg.norm(coef[:2]))))
    if slope > cfg.max_fit_slope_deg:
        return None
    # Include moderate deviations for roughness; exclude clearly raised objects.
    local = residual[np.abs(residual) <= cfg.max_step_m]
    roughness = float(np.sqrt(np.mean(local**2)))
    return dict(
        coef=coef,
        origin=origin,
        slope=slope,
        roughness=roughness,
        support=points[inliers, :2].copy(),
    )


def _height(plane, xy):
    return (np.asarray(xy) - plane["origin"]) @ plane["coef"][:2] + plane["coef"][2]


def estimate_local_ground(points, geometry, center, robot_xy, config):
    """Fit patches and connect them to a nearby low seed across continuous edges.

    Raised/disconnected patches are not accepted as ground. Close unsupported
    patches may use an adjacent accepted plane for obstacle detection only.
    There is intentionally no global percentile fallback on fit failure.
    """
    surface = GroundSurface(geometry, center, config)
    points = np.asarray(points, np.float64)
    if not len(points):
        return surface
    points = points[np.isfinite(points).all(axis=1)]
    i, j, inside = surface.indices(points)
    points, i, j = points[inside], i[inside], j[inside]
    if len(points) < config.min_cells:
        return surface
    n = geometry.size
    keys = i.astype(np.int64) * n + j
    order = np.lexsort((points[:, 2], keys))
    _, first, counts = np.unique(keys[order], return_index=True, return_counts=True)
    # A low quantile is a seed candidate, not a ground/obstacle height decision.
    selected = order[first + np.floor((counts - 1) * 0.2).astype(int)]
    lows = points[selected]
    patch_cells = max(3, int(round(config.patch_size_m / geometry.resolution)))
    patches_per_axis = math.ceil(n / patch_cells)
    low_i, low_j = i[selected], j[selected]
    patch_keys = (low_i // patch_cells) * patches_per_axis + low_j // patch_cells
    sort = np.argsort(patch_keys)
    unique, starts, lengths = np.unique(patch_keys[sort], return_index=True, return_counts=True)
    planes = {}
    for key, start, length in zip(unique, starts, lengths):
        plane = _fit_plane(lows[sort[start : start + length]], config)
        if plane is not None:
            planes[int(key)] = plane
    if not planes:
        return surface

    robot_xy = np.asarray(robot_xy, np.float64)[:2]
    candidates = []
    for key, plane in planes.items():
        distance = float(np.linalg.norm(plane["origin"] - robot_xy))
        if distance <= config.seed_radius_m:
            candidates.append((distance, key, float(_height(plane, robot_xy))))
    if not candidates:
        return surface
    # A disconnected table farther away cannot seed an entire free-space map.
    nearest = min(row[0] for row in candidates)
    near = [row for row in candidates if row[0] <= nearest + 0.5]
    seed_height = float(np.percentile([row[2] for row in near], 20))
    seed = min(near, key=lambda row: (abs(row[2] - seed_height), row[0]))[1]
    accepted = {seed}
    queue = deque([seed])

    def neighbours(key):
        pi, pj = divmod(key, patches_per_axis)
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            qi, qj = pi + di, pj + dj
            if 0 <= qi < patches_per_axis and 0 <= qj < patches_per_axis:
                yield qi * patches_per_axis + qj

    def boundary_points(left, right):
        ai, aj = divmod(left, patches_per_axis)
        bi, bj = divmod(right, patches_per_axis)
        # Both plane predictions are evaluated at the SAME edge positions;
        # comparing patch-centre heights would reject ordinary continuous slopes.
        if ai != bi:
            ii = max(ai, bi) * patch_cells - 0.5
            jj = np.array([aj * patch_cells, min((aj + 1) * patch_cells - 1, n - 1)])
        else:
            jj = max(aj, bj) * patch_cells - 0.5
            ii = np.array([ai * patch_cells, min((ai + 1) * patch_cells - 1, n - 1)])
        x, y = geometry.grid_to_world(ii, jj, center)
        return np.column_stack(np.broadcast_arrays(x, y))

    while queue:
        key = queue.popleft()
        for other in neighbours(key):
            if other not in planes:
                continue
            edge = boundary_points(key, other)
            jump = float(np.max(np.abs(_height(planes[key], edge) - _height(planes[other], edge))))
            # A real discontinuity remains a step, not another free ground plane.
            if other not in accepted and jump <= config.connect_height_m:
                accepted.add(other)
                queue.append(other)

    # Bound the domain of each accepted plane to observed support plus one cell.
    for key in accepted:
        plane = planes[key]
        pi, pj = divmod(key, patches_per_axis)
        ii, jj = np.meshgrid(
            np.arange(pi * patch_cells, min((pi + 1) * patch_cells, n)),
            np.arange(pj * patch_cells, min((pj + 1) * patch_cells, n)),
            indexing="ij",
        )
        x, y = geometry.grid_to_world(ii, jj, center)
        xy = np.column_stack((x.ravel(), y.ravel()))
        distance = np.linalg.norm(xy[:, None] - plane["support"][None], axis=2).min(axis=1)
        supported = distance <= geometry.resolution * 1.5
        hi, hj = ii.ravel()[supported], jj.ravel()[supported]
        surface.height[hi, hj] = _height(plane, xy[supported])
        surface.slope[hi, hj] = plane["slope"]
        surface.roughness[hi, hj] = plane["roughness"]
        # Step hazards are localized to the boundary, rather than blocking the
        # whole half-metre patch when a box touches one of its edges.
        surface.step[hi, hj] = 0.0
        surface.confidence[hi, hj] = 1.0
        for other in neighbours(key):
            if other not in planes:
                continue
            edge = boundary_points(key, other)
            jump = float(np.max(np.abs(_height(plane, edge) - _height(planes[other], edge))))
            near_edge = np.linalg.norm(xy[supported, None] - edge[None], axis=2).min(axis=1)
            # Distance to the segment, not only its endpoints.
            edge_vec = edge[1] - edge[0]
            denom = float(edge_vec @ edge_vec)
            if denom > 0:
                t = np.clip((xy[supported] - edge[0]) @ edge_vec / denom, 0, 1)
                near_edge = np.linalg.norm(
                    xy[supported] - (edge[0] + t[:, None] * edge_vec), axis=1
                )
            close = near_edge <= geometry.resolution * 1.5
            surface.step[hi[close], hj[close]] = np.maximum(
                surface.step[hi[close], hj[close]], jump
            )

    # Extrapolate only into observed cells and only near actual accepted support.
    oi, oj = low_i, low_j
    missing = surface.confidence[oi, oj] == 0
    oi, oj = oi[missing], oj[missing]
    if len(oi):
        wx, wy = geometry.grid_to_world(oi, oj, center)
        xy = np.column_stack((wx, wy))
        best = np.full(len(xy), np.inf)
        for key in accepted:
            plane = planes[key]
            lo = plane["support"].min(axis=0) - config.extrapolation_m
            hi = plane["support"].max(axis=0) + config.extrapolation_m
            nearby = np.flatnonzero(((xy >= lo) & (xy <= hi)).all(axis=1))
            # Chunking bounds temporary allocations on dense near-field clouds.
            for start in range(0, len(nearby), 128):
                subset = nearby[start : start + 128]
                dist = np.linalg.norm(xy[subset, None] - plane["support"][None], axis=2).min(axis=1)
                use = (dist <= config.extrapolation_m) & (dist < best[subset])
                idx = subset[use]
                if not len(idx):
                    continue
                best[idx] = dist[use]
                hi, hj = oi[idx], oj[idx]
                surface.height[hi, hj] = _height(plane, xy[idx])
                surface.slope[hi, hj] = plane["slope"]
                surface.roughness[hi, hj] = plane["roughness"]
                surface.step[hi, hj] = 0.0
                surface.confidence[hi, hj] = 0.5
    return surface
