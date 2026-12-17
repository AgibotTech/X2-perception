"""CPU control/TF and final ROS publication for the device-resident threshold map.

This controller never receives point/depth arrays. The native inference stream
owns all map arithmetic; Python passes only pose scalars and reads final maps.
"""

import json
import math
import time
import numpy as np
import rclpy
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformListener, TransformException
from open_perception.grid_layout import GridGeometry
from open_perception.grid_map_builder import build_grid_map_message
from open_perception.planar_outputs import occupancy_message
from open_perception.qos_profiles import SENSOR_OUTPUT_QOS
from open_perception.semantic_projection import quaternion_matrix


# The rolling map is expressed in the body frame; the world frame is only used
# to reframe history between frames. Closed-source localization publishes
# map <- base_link; FAST-LIO publishes camera_init <- body_zup.
WORLD_FRAMES = {"base_link": "map", "body_zup": "camera_init"}


def world_frame_for(body_frame):
    if body_frame not in WORLD_FRAMES:
        raise ValueError(f"Unsupported fixed frame: {body_frame}")
    return WORLD_FRAMES[body_frame]


class ThresholdMapPublisher:
    def __init__(self, node, args, optical_frame):
        self.node, self.args, self.optical_frame = node, args, optical_frame
        self.body_frame = getattr(args, "cuda_map_frame", "base_link")
        self.world_frame = world_frame_for(self.body_frame)
        self.geometry = GridGeometry(8.0, 0.1)
        self.buffer = Buffer(cache_time=Duration(seconds=10))
        self.tf_node = rclpy.create_node("threshold_map_tf", use_global_arguments=False)
        self.listener = TransformListener(
            self.buffer,
            self.tf_node,
            spin_thread=True,
            qos=QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.grid_pub = node.create_publisher(
            GridMap, "/open_perception/grid_map", SENSOR_OUTPUT_QOS
        )
        self.occupancy_pub = node.create_publisher(
            OccupancyGrid, "/open_perception/occupancy_grid", SENSOR_OUTPUT_QOS
        )
        self.diagnostics = node.create_publisher(
            String, "/open_perception/grid_diagnostics", SENSOR_OUTPUT_QOS
        )
        self.previous_body = self.previous_camera = None
        self.completed, self.frame_ready, self.last_stamp = 0, False, 0
        self.runner = None

    def configure(self, runner):
        self.runner = runner
        runner.configure_threshold_map(
            self.geometry.size,
            self.geometry.resolution,
            self.args.grid_obstacle_min_height,
            self.args.grid_obstacle_max_height,
            0.5,
        )

    def transform(self, target, source):
        tf = self.buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=0))
        q, t = tf.transform.rotation, tf.transform.translation
        rotation = quaternion_matrix(q.x, q.y, q.z, q.w)
        translation = np.array([t.x, t.y, t.z], np.float64)
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            raise ValueError("Nonfinite threshold-map TF")
        return rotation, translation, tf

    def prepare(self, pair):
        started = time.monotonic_ns()
        stamp_ns = int(pair.left.stamp_ns)
        stamp = stamp_ns / 1e9
        pose = np.zeros(30, np.float64)
        self.frame_ready = False
        try:
            rotation, translation, _ = self.transform(self.body_frame, self.optical_frame)
        except TransformException as exc:
            self.node.get_logger().warning(str(exc), throttle_duration_sec=5)
            self.runner.set_threshold_map_pose(pose.tolist())
            return False
        body = None
        try:
            wr, wt, tf = self.transform(self.world_frame, self.body_frame)
            age = (
                self.node.get_clock().now().nanoseconds
                - tf.header.stamp.sec * 10**9
                - tf.header.stamp.nanosec
            ) / 1e9
            if (
                -0.1 <= age <= 2
                and np.allclose(wr[2], (0, 0, 1), atol=1e-5)
                and np.allclose(wr[:, 2], (0, 0, 1), atol=1e-5)
            ):
                body = wr, wt, stamp
        except TransformException:
            pass  # Deliberate per-frame reset when the world transform is unavailable.
        motion_rotation = body[0] @ rotation if body is not None else rotation
        confidence = 1.0
        if self.previous_camera is not None and stamp - self.previous_camera[0] > 0.001:
            angle = np.clip((np.trace(motion_rotation @ self.previous_camera[1].T) - 1) / 2, -1, 1)
            rate = math.acos(float(angle)) / (stamp - self.previous_camera[0])
            confidence = (
                1 if rate <= 0.05 else (0.05 if rate >= 1.5 else 1 - (rate - 0.05) / 1.45 * 0.95)
            )
        self.previous_camera = stamp, motion_rotation.copy()
        reset = (
            body is None
            or self.previous_body is None
            or stamp <= self.previous_body[2]
            or stamp - self.previous_body[2] > 1
        )
        history_r, history_t = np.eye(3), np.zeros(3)
        if not reset:
            old_r, old_t, _ = self.previous_body
            history_r, history_t = body[0].T @ old_r, body[0].T @ (old_t - body[1])
        self.previous_body = body
        pose[:9], pose[9:12] = rotation.ravel(), translation
        pose[12:21], pose[21:24] = history_r.ravel(), history_t
        pose[24:26] = self.geometry.snap_center(*translation[:2])
        pose[26:30] = stamp, confidence, int(reset), 1
        self.runner.set_threshold_map_pose(pose.tolist())
        self.center = tuple(pose[24:26])
        self.frame_ready = True
        self.last_stamp = stamp_ns
        self.prepare_ms = (time.monotonic_ns() - started) / 1e6
        return True

    def publish(self, pair, timings):
        if not self.frame_ready or self.last_stamp != int(pair.left.stamp_ns):
            return
        start = time.monotonic_ns()
        packed = self.runner.threshold_map_snapshot().reshape(8, 80, 80)
        occupancy = self.runner.threshold_map_occupancy().astype(np.int8).ravel()
        stats = self.runner.threshold_map_statistics().ravel()
        names = ("elevation", "semantic", "freespace", "dynamic")
        snapshot = dict(zip(names, packed[:4]))
        snapshot.update(
            center=self.center, _wire_layers=dict(zip(names, packed[4:])), _occupancy=occupancy
        )
        header = Header()
        header.stamp.sec, header.stamp.nanosec = divmod(self.last_stamp, 10**9)
        header.frame_id = self.body_frame
        if self.grid_pub.get_subscription_count():
            self.grid_pub.publish(build_grid_map_message(header, self.geometry, snapshot))
        if self.occupancy_pub.get_subscription_count():
            self.occupancy_pub.publish(occupancy_message(header, self.geometry, snapshot))
        self.completed += 1
        profile = dict(
            event="DEPTH_GRID_PUBLISHED",
            stamp_ns=self.last_stamp,
            frames=self.completed,
            geometry_input="native_device_points",
            ground_model="ground_local_planes_threshold_cuda",
            map_gpu_ms=timings["threshold_map"],
            map_prepare_ms=self.prepare_ms,
            message_publish_ms=(time.monotonic_ns() - start) / 1e6,
            capture_to_publish_ms=(time.time_ns() - self.last_stamp) / 1e6,
            queue_ms=0,
            points=int(stats[2]),
            high_removed=int(stats[3]),
            retained_points=int(stats[4]),
            obstacle_cells=int(stats[5]),
            free_cells=int(stats[6]),
            ground_z=float(stats[1]) if np.isfinite(stats[1]) else None,
            obstacle_height_min_m=self.args.grid_obstacle_min_height,
            obstacle_height_max_m=self.args.grid_obstacle_max_height,
        )
        msg = String()
        msg.data = json.dumps(profile, allow_nan=False)
        self.diagnostics.publish(msg)

    def close(self):
        self.listener.unregister()
        self.listener.executor.shutdown(timeout_sec=2)
        self.listener.dedicated_listener_thread.join(timeout=2)
        self.tf_node.destroy_node()
