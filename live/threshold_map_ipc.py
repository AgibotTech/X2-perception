"""Device-resident map with TF and ROS publication in separate processes.

Only poses and final map snapshots cross process boundaries. Intermediate
depth, points and map arithmetic remain on the existing CUDA inference stream.
"""

import argparse
import json
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener

from latest_slot import LatestSlot
from threshold_map import ThresholdMapPublisher, world_frame_for
from open_perception.grid_layout import GridGeometry
from open_perception.grid_map_builder import build_grid_map_message
from open_perception.planar_outputs import occupancy_message
from open_perception.qos_profiles import SENSOR_OUTPUT_QOS
from open_perception.semantic_projection import quaternion_matrix


POSE = struct.Struct("<qqqII24d")
MAP = struct.Struct("<qQ2d3d7f")
MAP_SHAPE = (8, 80, 80)
LAYERS_BYTES = int(np.prod(MAP_SHAPE)) * 4
OCCUPANCY_BYTES = 80 * 80
MAP_BYTES = MAP.size + LAYERS_BYTES + OCCUPANCY_BYTES
POSE_MAX_AGE_NS = 250_000_000
MAP_MAX_AGE_NS = 500_000_000


def parent_closed(fd):
    if not select.select([fd], [], [], 0)[0]:
        return False
    return os.read(fd, 1) == b""


def pose_snapshot(buffer, optical_frame, body_frame, world_frame):
    """Pack latest transforms; absence and source timestamps are explicit."""
    values = []
    valid = []
    stamps = []
    for target, source in ((body_frame, optical_frame), (world_frame, body_frame)):
        try:
            tf = buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=0))
            q, t = tf.transform.rotation, tf.transform.translation
            rotation = quaternion_matrix(q.x, q.y, q.z, q.w)
            translation = np.array([t.x, t.y, t.z], np.float64)
            array = np.concatenate((rotation.ravel(), translation))
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite threshold-map TF")
            stamp = tf.header.stamp.sec * 10**9 + tf.header.stamp.nanosec
            # Static transforms have stamp zero. Dynamic camera poses must be fresh.
            age = time.time_ns() - stamp
            fresh = stamp == 0 or -100_000_000 <= age <= 2_000_000_000
        except TransformException:
            array, stamp, fresh = np.zeros(12), 0, False
        values.extend(array)
        stamps.append(stamp)
        valid.append(int(fresh))
    return POSE.pack(time.monotonic_ns(), *stamps, *valid, *values)


def tf_worker(args):
    slot = LatestSlot(Path(args.directory) / "pose", POSE.size)
    node = rclpy.create_node("threshold_map_tf_worker", use_global_arguments=False)
    buffer = Buffer(cache_time=Duration(seconds=10))
    listener = TransformListener(
        buffer,
        node,
        spin_thread=False,
        qos=QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
    )
    timer = node.create_timer(
        1 / 60,
        lambda: slot.write(
            pose_snapshot(buffer, args.optical_frame, args.map_frame, args.world_frame)
        ),
    )
    (Path(args.directory) / "tf.ready").touch()
    try:
        while rclpy.ok() and not parent_closed(args.lifeline):
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        node.destroy_timer(timer)
        listener.unregister()
        node.destroy_node()
        slot.close()


def decode_map(payload):
    if len(payload) != MAP_BYTES:
        raise ValueError("Final map packet size mismatch")
    metadata = MAP.unpack_from(payload)
    packed = np.frombuffer(payload, np.float32, count=8 * 80 * 80, offset=MAP.size).reshape(
        MAP_SHAPE
    )
    occupancy = np.frombuffer(payload, np.int8, count=80 * 80, offset=MAP.size + LAYERS_BYTES)
    names = ("elevation", "semantic", "freespace", "dynamic")
    snapshot = dict(zip(names, packed[:4]))
    snapshot.update(
        center=metadata[2:4], _wire_layers=dict(zip(names, packed[4:])), _occupancy=occupancy
    )
    return metadata, snapshot


def publisher_worker(args):
    slot = LatestSlot(Path(args.directory) / "map", MAP_BYTES)
    node = rclpy.create_node("threshold_map_publish_worker", use_global_arguments=False)
    geometry = GridGeometry(8.0, 0.1)
    grid = node.create_publisher(GridMap, "/open_perception/grid_map", SENSOR_OUTPUT_QOS)
    occupancy = node.create_publisher(
        OccupancyGrid, "/open_perception/occupancy_grid", SENSOR_OUTPUT_QOS
    )
    diagnostics = node.create_publisher(
        String, "/open_perception/grid_diagnostics", SENSOR_OUTPUT_QOS
    )
    sequence = completed = skipped = expired = 0
    (Path(args.directory) / "publisher.ready").touch()
    try:
        while rclpy.ok() and not parent_closed(args.lifeline):
            ready = select.select([args.notify, args.lifeline], [], [], 0.25)[0]
            if args.lifeline in ready:
                break
            if args.notify not in ready:
                continue
            while True:
                try:
                    if not os.read(args.notify, 4096):
                        return
                except BlockingIOError:
                    break
            item = slot.read(sequence)
            if item is None:
                continue
            current, payload = item
            skipped += current - sequence - 1
            sequence = current
            metadata, snapshot = decode_map(payload)
            stamp, written, _, _, prepare_ms, gpu_ms, snapshot_ms, *stats = metadata
            if time.monotonic_ns() - written > MAP_MAX_AGE_NS:
                expired += 1
                continue
            started = time.monotonic_ns()
            header = Header()
            header.stamp.sec, header.stamp.nanosec = divmod(stamp, 10**9)
            header.frame_id = args.map_frame
            if grid.get_subscription_count():
                grid.publish(build_grid_map_message(header, geometry, snapshot))
            if occupancy.get_subscription_count():
                occupancy.publish(occupancy_message(header, geometry, snapshot))
            completed += 1
            profile = dict(
                event="DEPTH_GRID_PUBLISHED",
                stamp_ns=stamp,
                frames=completed,
                geometry_input="native_device_points",
                ground_model="ground_local_planes_threshold_cuda_ipc",
                map_gpu_ms=gpu_ms,
                map_prepare_ms=prepare_ms,
                snapshot_copy_ms=snapshot_ms,
                message_publish_ms=(time.monotonic_ns() - started) / 1e6,
                queue_ms=(started - written) / 1e6,
                capture_to_publish_ms=(time.time_ns() - stamp) / 1e6,
                points=int(stats[2]),
                high_removed=int(stats[3]),
                retained_points=int(stats[4]),
                obstacle_cells=int(stats[5]),
                free_cells=int(stats[6]),
                ground_z=stats[1] if np.isfinite(stats[1]) else None,
                obstacle_height_min_m=args.minimum,
                obstacle_height_max_m=args.maximum,
                ipc_sequence=sequence,
                ipc_skipped=skipped,
                ipc_expired=expired,
            )
            message = String()
            message.data = json.dumps(profile, allow_nan=False)
            diagnostics.publish(message)
    finally:
        node.destroy_node()
        slot.close()


class ThresholdMapIpc(ThresholdMapPublisher):
    """Reuse the reference pose/history policy without a parent TF listener."""

    def __init__(self, node, args, optical_frame):
        self.node, self.args, self.optical_frame = node, args, optical_frame
        self.body_frame = getattr(args, "cuda_map_frame", "base_link")
        self.world_frame = world_frame_for(self.body_frame)
        self.geometry = GridGeometry(8.0, 0.1)
        self.previous_body = self.previous_camera = None
        self.frame_ready, self.last_stamp, self.runner = False, 0, None
        self.pose_sequence = self.pose_packet = None
        self.handoff_ms = 0.0
        self.handoff_skipped = 0
        self.workers = []
        self.closed = False
        self.started_ns = time.monotonic_ns()
        self.workers_ready = False
        self.directory = Path(tempfile.mkdtemp(prefix="las-threshold-ipc-"))
        self.pose_slot = LatestSlot(self.directory / "pose", POSE.size, create=True)
        self.map_slot = LatestSlot(self.directory / "map", MAP_BYTES, create=True)
        self.notify_read, self.notify_write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            for role in ("tf", "publisher"):
                read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--role",
                    role,
                    "--directory",
                    str(self.directory),
                    "--lifeline",
                    str(read),
                    "--optical-frame",
                    optical_frame,
                    "--map-frame",
                    self.body_frame,
                    "--world-frame",
                    self.world_frame,
                    "--minimum",
                    str(args.grid_obstacle_min_height),
                    "--maximum",
                    str(args.grid_obstacle_max_height),
                ]
                inherited = [read]
                if role == "publisher":
                    command += ["--notify", str(self.notify_read)]
                    inherited.append(self.notify_read)
                try:
                    process = subprocess.Popen(command, pass_fds=inherited, start_new_session=True)
                except BaseException:
                    os.close(write)
                    raise
                finally:
                    os.close(read)
                self.workers.append((process, write))
            os.close(self.notify_read)
            self.notify_read = None
            node.get_logger().info("CUDA threshold map: independent TF and publication processes")
        except BaseException:
            self.close()
            raise

    def transform(self, target, source):
        packet = self.pose_packet
        camera = target == self.body_frame
        if not packet[3 if camera else 4]:
            raise TransformException("Required transform unavailable in TF worker")
        offset = 5 if camera else 17
        rotation = np.array(packet[offset : offset + 9]).reshape(3, 3)
        translation = np.array(packet[offset + 9 : offset + 12])
        sec, nanosec = divmod(packet[1 if camera else 2], 10**9)
        tf = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec))
        )
        return rotation, translation, tf

    def prepare(self, pair):
        for process, _ in self.workers:
            if process.poll() is not None:
                raise RuntimeError(
                    f"Threshold map worker {process.pid} exited: {process.returncode}"
                )
        if not self.workers_ready:
            self.workers_ready = all(
                (self.directory / f"{role}.ready").exists() for role in ("tf", "publisher")
            )
            if not self.workers_ready and time.monotonic_ns() - self.started_ns > 30_000_000_000:
                raise RuntimeError("Threshold map workers did not initialize within 30 seconds")
        item = self.pose_slot.read(self.pose_sequence or 0)
        if item is not None:
            self.pose_sequence, payload = item
            if len(payload) != POSE.size:
                raise ValueError("TF packet size mismatch")
            self.pose_packet = POSE.unpack(payload)
        if (
            self.pose_packet is None
            or not 0 <= time.monotonic_ns() - self.pose_packet[0] <= POSE_MAX_AGE_NS
        ):
            self.frame_ready = False
            self.previous_body = self.previous_camera = None
            self.runner.set_threshold_map_pose([0.0] * 30)
            self.node.get_logger().warning(
                "CUDA map skipped: TF worker snapshot missing or stale", throttle_duration_sec=5
            )
            return False
        return super().prepare(pair)

    def publish(self, pair, timings):
        if not self.frame_ready or self.last_stamp != int(pair.left.stamp_ns):
            return
        started = time.monotonic_ns()
        packed = self.runner.threshold_map_snapshot()
        occupancy = self.runner.threshold_map_occupancy().astype(np.int8).ravel()
        stats = self.runner.threshold_map_statistics().ravel()
        metadata = MAP.pack(
            self.last_stamp,
            time.monotonic_ns(),
            *self.center,
            self.prepare_ms,
            timings["threshold_map"],
            (time.monotonic_ns() - started) / 1e6,
            *stats,
        )
        sequence = self.map_slot.write(metadata, packed, occupancy)
        self.handoff_ms = (time.monotonic_ns() - started) / 1e6
        if sequence is None:
            self.handoff_skipped += 1
            return
        try:
            os.write(self.notify_write, b"\x01")
        except BlockingIOError:
            pass  # The consumer already has a pending wakeup and reads the latest slot.

    def close(self):
        if self.closed:
            return
        self.closed = True
        for _, write in self.workers:
            os.close(write)
        for process, _ in self.workers:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for fd in (self.notify_read, self.notify_write):
            if fd is not None:
                os.close(fd)
        self.pose_slot.close()
        self.map_slot.close()
        shutil.rmtree(self.directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("tf", "publisher"), required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--lifeline", type=int, required=True)
    parser.add_argument("--notify", type=int)
    parser.add_argument("--optical-frame", required=True)
    parser.add_argument("--map-frame", default="base_link")
    parser.add_argument("--world-frame", default="map")
    parser.add_argument("--minimum", type=float, default=0.15)
    parser.add_argument("--maximum", type=float, default=1.6)
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        (tf_worker if args.role == "tf" else publisher_worker)(args)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # SIGINT can close the ROS context between the loop check and a ROS call.
        # Suppress that shutdown race, while preserving errors in a live context.
        if rclpy.ok():
            raise
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
