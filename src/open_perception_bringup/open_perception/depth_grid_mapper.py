"""Geometry-only depth mapping, independent of object detection and ROS callbacks."""

import math
import time

import numpy as np

from open_perception.elevation_fusion import (
    ElevationFusion,
    estimate_ground_z,
    prepare_scene_points,
)
from open_perception.grid_layout import GridGeometry
from open_perception.local_ground import GroundConfig, estimate_local_ground
from open_perception.map_snapshot import build_map_snapshot
from open_perception.patchwork_ground import PatchworkGround
from open_perception.semantic_projection import scene_points


DEFAULTS = dict(
    fixed_frame="base_link",
    grid_map_length_m=8.0,
    grid_map_resolution_m=0.1,
    scene_projection_stride=4,
    min_depth_m=0.2,
    max_depth_m=10.0,
    obstacle_height_m=0.2,
    max_static_height_above_ground_m=1.8,
    ground_model_mode="patchwork",
    ground_geometry_backend="cpu",
    ground_sensor_height_m=1.17,
    publish_ground_layers=False,
    elevation_ttl_sec=0.5,
    ground_z_median_window=5,
    full_trust_angular_rate=0.05,
    zero_trust_angular_rate=1.5,
    min_confidence_weight=0.05,
)
DEFAULTS.update({"ground_" + key: value for key, value in GroundConfig().__dict__.items()})


class DepthGridMapper:
    """Own rolling-map history; call from exactly one mapping worker."""

    def __init__(self, settings):
        self.settings = dict(DEFAULTS, **settings)
        cfg = self.settings
        if (
            not 0.1 <= cfg["grid_map_length_m"] <= 50
            or not 0.01 <= cfg["grid_map_resolution_m"] <= 1
            or not 0 < cfg["min_depth_m"] < cfg["max_depth_m"]
            or cfg["scene_projection_stride"] < 1
            or cfg["ground_model_mode"] not in ("patchwork", "local", "legacy")
            or cfg["ground_geometry_backend"] not in ("cpu", "cuda")
            or cfg["elevation_ttl_sec"] <= 0
        ):
            raise ValueError("Invalid depth-grid geometry, range or ground configuration")
        self.geometry = GridGeometry(cfg["grid_map_length_m"], cfg["grid_map_resolution_m"])
        self.fusion = ElevationFusion(self.geometry, cfg["obstacle_height_m"])
        self.ground_config = GroundConfig(
            **{key: cfg["ground_" + key] for key in GroundConfig.__dataclass_fields__}
        )
        if self.ground_config.patch_size_m < 3 * self.geometry.resolution:
            raise ValueError("Ground patch must cover at least three grid cells")
        self.ground = (
            PatchworkGround(cfg["ground_sensor_height_m"], cfg["ground_geometry_backend"])
            if cfg["ground_model_mode"] == "patchwork"
            else None
        )
        self.previous_body_pose = None
        self.previous_camera_pose = None

    def _confidence(self, rotation, stamp):
        previous = self.previous_camera_pose
        self.previous_camera_pose = stamp, rotation.copy()
        rate = 0.0
        if previous is not None and stamp - previous[0] > 1e-3:
            cosine = np.clip((np.trace(rotation @ previous[1].T) - 1) / 2, -1.0, 1.0)
            rate = math.acos(float(cosine)) / (stamp - previous[0])
        cfg = self.settings
        lo, hi = cfg["full_trust_angular_rate"], cfg["zero_trust_angular_rate"]
        if rate <= lo:
            return 1.0
        if rate >= hi or hi <= lo:
            return cfg["min_confidence_weight"]
        return 1 - (rate - lo) / (hi - lo) * (1 - cfg["min_confidence_weight"])

    def process(
        self,
        depth,
        intrinsics,
        rotation,
        translation,
        robot_center,
        body_pose,
        stamp,
        camera_points=None,
    ):
        """Keep the existing projection, terrain, history and fusion rules unchanged.

        body_pose is the latest world<-body transform, or None for a deliberate
        per-frame reset when base_link is not gravity-aligned. No detections or
        masks are used: all visible obstacles, including people, enter geometry.
        """
        cfg = self.settings
        started = time.perf_counter()
        cpu_started = time.thread_time()
        motion_rotation = body_pose[0] @ rotation if body_pose is not None else rotation
        confidence = self._confidence(motion_rotation, stamp)
        if camera_points is None:
            points = scene_points(
                depth,
                intrinsics,
                rotation,
                translation,
                stride=cfg["scene_projection_stride"],
                min_depth=cfg["min_depth_m"],
                max_depth=cfg["max_depth_m"],
                exclude_mask=None,
                return_pixels=False,
                edge_thresh=0.0,
                robot_center=robot_center,
            )
        else:
            if cfg["scene_projection_stride"] != 4:
                raise ValueError("Native cloud input requires stride 4")
            camera_points = np.asarray(camera_points, dtype=np.float32).reshape(-1, 3)
            valid = (
                np.isfinite(camera_points).all(axis=1)
                & (camera_points[:, 2] >= cfg["min_depth_m"])
                & (camera_points[:, 2] <= cfg["max_depth_m"])
            )
            points = (
                camera_points[valid] @ np.asarray(rotation).T + np.asarray(translation)
            ).astype(np.float32)
        projected = time.perf_counter()
        cpu_projected = time.thread_time()
        origin = translation[:2]
        previous = self.previous_body_pose
        if body_pose is None:
            if cfg["fixed_frame"] == "base_link":
                self.fusion.reset(origin)
                self.previous_body_pose = None
            else:
                self.fusion.move(origin)
        else:
            wr, wt = body_pose
            if (
                previous is None
                or stamp <= previous[2]
                or stamp - previous[2] > max(cfg["elevation_ttl_sec"], 1.0)
            ):
                self.fusion.reset(origin)
            else:
                old_r, old_t, _ = previous
                self.fusion.reframe(origin, wr.T @ old_r, wr.T @ (old_t - wt))
            self.previous_body_pose = wr.copy(), wt.copy(), stamp
        moved = time.perf_counter()
        cpu_moved = time.thread_time()
        gi, gj = self.geometry.world_to_grid(points[:, 0], points[:, 1], self.fusion.center)
        n = self.geometry.size
        points = points[(gi >= 0) & (gi < n) & (gj >= 0) & (gj < n)]
        ground_model, ground_z = None, None
        if self.ground is not None:
            ground_model = self.ground.estimate(
                points, self.geometry, self.fusion.center, translation, self.ground_config
            )
        elif cfg["ground_model_mode"] == "local":
            ground_model = estimate_local_ground(
                points, self.geometry, self.fusion.center, origin, self.ground_config
            )
        else:
            ground_z = self.fusion.smooth_ground_z(
                estimate_ground_z(points), window=cfg["ground_z_median_window"]
            )
        terrain_done = time.perf_counter()
        cpu_terrain_done = time.thread_time()
        cuda_scene = self.ground is not None
        if not cuda_scene:
            points, ground_z, _, _ = prepare_scene_points(
                points,
                ground_z=ground_z,
                obstacle_height=cfg["obstacle_height_m"],
                max_height_above_ground=cfg["max_static_height_above_ground_m"],
                ground_model=ground_model,
            )
        self.fusion.decay()
        self.fusion.expire(stamp, ttl_sec=cfg["elevation_ttl_sec"])
        if len(points) or ground_model is not None:
            self.fusion.update(
                points,
                ground_z=ground_z,
                stamp_sec=stamp,
                dynamic=None,
                confidence=confidence,
                ground_model=ground_model,
                max_height_above_ground=(
                    cfg["max_static_height_above_ground_m"] if cuda_scene else None
                ),
            )
        fused = time.perf_counter()
        cpu_fused = time.thread_time()
        snapshot = build_map_snapshot(
            self.fusion, None, stamp, include_ground=cfg["publish_ground_layers"]
        )
        ended = time.perf_counter()
        cpu_ended = time.thread_time()
        profile = dict(
            projection_ms=(projected - started) * 1000,
            map_move_ms=(moved - projected) * 1000,
            ground_ms=(terrain_done - moved) * 1000,
            fusion_ms=(fused - terrain_done) * 1000,
            snapshot_ms=(ended - fused) * 1000,
            mapper_ms=(ended - started) * 1000,
            points=len(points),
            confidence=confidence,
        )
        profile.update(
            mapper_thread_cpu_ms=(cpu_ended - cpu_started) * 1000,
            ground_thread_cpu_ms=(cpu_terrain_done - cpu_moved) * 1000,
            fusion_thread_cpu_ms=(cpu_fused - cpu_terrain_done) * 1000,
        )
        if ground_model is not None and hasattr(ground_model, "native_ms"):
            profile["segmentation_native_ms"] = ground_model.native_ms
        return snapshot, profile
