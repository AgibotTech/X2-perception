#!/usr/bin/env python3
"""Receive stereo DMA buffers, run TensorRT inference and publish ROS point clouds.

Importing this module does not initialize ROS, cameras or CUDA. The default live
path uses the fixed 640x288 GPU pipeline; CPU helpers support offline comparison.
"""
import array
import importlib.util
import json
import os
import socket
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


geometry = load_module("stereo_geometry", Path(__file__).with_name("stereo_geometry.py"))
preprocessing = load_module("stereo_preprocess", Path(__file__).with_name("stereo_preprocess.py"))
live_options = load_module("stereo_options", Path(__file__).with_name("stereo_options.py"))
NAMESPACE = "/open_perception"
SOCKETS = {
    e: f"/tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_{e}_rgb_image.sock"
    for e in ("left", "right")
}


def stage(event, **fields):
    print(
        json.dumps(
            dict(event=event, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **fields),
            allow_nan=False,
        ),
        flush=True,
    )


def predictor_factory(root, *, model="las"):
    predictor_path = Path(root) / "python/stereo_predictor.py"
    predictor_module = load_module("stereo_predictor_live", predictor_path)
    return predictor_module.StereoTrtPredictor(
        root, model=model, enable_timing=True, deployment=True
    )


def preview_image_and_info(rect, kind, eye, bgr):
    """Resize display only; model inputs and point-cloud geometry are independent."""
    fields = geometry.camera_info_fields(rect, eye, kind == "raw")
    if bgr.shape[:2] != (fields["height"], fields["width"]):
        raise ValueError("Preview image/calibration dimensions mismatch")
    width, height = 640, 480
    sx, sy = width / fields["width"], height / fields["height"]
    for key, columns in (("k", 3), ("p", 4)):
        matrix = np.asarray(fields[key], np.float64).reshape(3, columns).copy()
        matrix[0] *= sx
        matrix[1] *= sy
        fields[key] = matrix.ravel().tolist()
    fields.update(width=width, height=height)
    image = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return image, fields


def process_pair(
    pair,
    rect,
    recorder,
    predictor,
    stride=4,
    prefilter=None,
    scaler=None,
    edge=None,
    near=0.2,
    far=10.0,
    native_depth=False,
):
    """CPU reference path for rectification, prediction and cloud projection.

    Optional temporal blending, scaling and edge filtering are applied only when
    supplied by the caller. The deployed 640x288 runtime uses GpuPipeline instead.
    """
    start = time.monotonic_ns()
    left, right = geometry.rectify_pair(pair, rect, recorder)
    rect_done = time.monotonic_ns()
    # Keep the exact BGR values handed to predict; protect against accidental mutation.
    left.setflags(write=False)
    right.setflags(write=False)
    feed_left, feed_right, extra = left, right, {}
    if prefilter is not None:
        feed_left, feed_right, extra = prefilter.apply(int(pair.left.stamp_ns), left, right)
    if scaler is not None:
        feed_left, feed_right = scaler.down(feed_left), scaler.down(feed_right)
    pre_done = time.monotonic_ns()
    disparity = predictor.predict(feed_left, feed_right)
    if scaler is not None and not native_depth:
        disparity = scaler.up_disparity(disparity)
    infer_done = time.monotonic_ns()
    depth = geometry.filtered_depth(disparity, rect, near, far)
    edge_removed = None
    if edge is not None:
        depth, edge_removed = preprocessing.depth_edge_filter(
            depth, edge["k"], edge["tau"], edge["isolated_only"]
        )
    cloud_image, projection = left, rect["projections"][0]
    if scaler is not None and native_depth:
        if disparity.shape != (scaler.size[1], scaler.size[0]):
            raise ValueError("Native depth must match engine input dimensions")
        cloud_image = scaler.down(left)  # original colours, not temporally blended model pixels
        projection = projection.copy()
        projection[:2] *= scaler.scale_x
    points = geometry.depth_to_points(depth, cloud_image, projection, stride)
    metric = dict(
        rectification_ms=(rect_done - start) / 1e6,
        inference_ms=(infer_done - pre_done) / 1e6,
        geometry_ms=(time.monotonic_ns() - infer_done) / 1e6,
        depth_wh=[int(depth.shape[1]), int(depth.shape[0])],
        pair_wait_age_s=(start - pair.oldest_receipt_ns) / 1e9,
        skew_ms=pair.skew_ms,
        left_stamp_ns=int(pair.left.stamp_ns),
        right_stamp_ns=int(pair.right.stamp_ns),
        points=len(points),
    )
    if prefilter is not None or scaler is not None:
        metric["preprocess_ms"] = (pre_done - rect_done) / 1e6
        metric.update(extra)
    if edge is not None:
        metric["edge_filtered_pixels"] = edge_removed
    return (left, right, points), metric


class CameraReceiver(threading.Thread):
    """Receive one eye on its own thread and reconnect until shutdown."""

    def __init__(self, eye, pipeline, socket_factory=socket.socket):
        super().__init__(name="perception-camera-" + eye, daemon=True)
        self.eye, self.pipeline, self.socket_factory = eye, pipeline, socket_factory
        self.lock = threading.Lock()
        self.sock = None
        self.received_ns = 0
        self.frames = 0
        self.reconnects = 0

    def close_own_socket(self):
        with self.lock:
            if self.sock is not None:
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def run(self):
        pipeline = self.pipeline
        while not pipeline.stop_event.is_set():
            try:
                with self.socket_factory(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    connection.settimeout(0.5)
                    with self.lock:
                        self.sock = connection
                    connection.connect(SOCKETS[self.eye])
                    stage("CAMERA_CONNECTED", eye=self.eye)
                    while not pipeline.stop_event.is_set():
                        # Trusted copy_frame completes mmap copy, ACK and FD close before return.
                        frame = pipeline.recorder.copy_frame(connection)
                        if (
                            frame.meta.get("frame_id") != geometry.SOURCE_FRAMES[self.eye]
                            or pipeline.recorder.validate_nv12(frame.meta) != geometry.RAW_WH
                        ):
                            raise ValueError("Camera eye/dimensions mismatch")
                        self.received_ns = frame.received_ns
                        self.frames += 1
                        if pipeline.mailbox.add(self.eye, frame):
                            pipeline.previews[self.eye].put(frame)
            except (PermissionError, ValueError) as exc:
                if not pipeline.stop_event.is_set():
                    pipeline.fail(f"camera {self.eye}: {exc}")
                return
            except (OSError, EOFError) as exc:
                if not pipeline.stop_event.is_set():
                    self.reconnects += 1
                    pipeline.mailbox.reset_stream(self.eye)
                    # Flush preview slots along with inference generation.
                    for slot in pipeline.previews.values():
                        slot.take(0)
                    stage("CAMERA_DISCONNECTED", eye=self.eye, error=str(exc))
                    pipeline.stop_event.wait(0.5)
            except Exception as exc:
                if not pipeline.stop_event.is_set():
                    pipeline.fail(f"camera {self.eye}: {type(exc).__name__}: {exc}")
                return
            finally:
                with self.lock:
                    self.sock = None


class LivePipeline:
    """Own bounded input queues, inference scheduling and worker shutdown.

    Predictor and publication callbacks are injectable. Camera receipt threads
    copy buffers without decoding images or publishing ROS messages.
    """

    def __init__(
        self, args, rect, recorder, publish_raw, publish_result, factory=predictor_factory
    ):
        self.args, self.rect, self.recorder = args, rect, recorder
        self.publish_raw, self.publish_result, self.factory = publish_raw, publish_result, factory
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.error = None
        self.mailbox = geometry.LatestStereo(
            args.pair_tolerance_ms, args.eye_queue, args.max_pair_age, args.max_frame_bytes
        )
        self.previews = {e: geometry.LatestValue() for e in ("left", "right")}
        self.early_images = geometry.LatestValue()
        self.async_images = os.environ.get("FFS_ASYNC_IMAGES", "0") == "1"
        self.receivers = [CameraReceiver(e, self) for e in ("left", "right")]
        self.workers = [
            threading.Thread(target=self.infer, name="perception-inference", daemon=True),
        ]
        if self.async_images:
            self.workers.append(
                threading.Thread(
                    target=self.publish_early_images, name="perception-image-publisher", daemon=True
                )
            )
        if getattr(args, "preview_mode", "all") in ("all", "raw-stereo"):
            self.workers.append(
                threading.Thread(target=self.preview, name="perception-raw-preview", daemon=True)
            )
        self.started_ns = time.monotonic_ns()
        self.loaded = False
        self.counts = Counter()
        self.metrics = deque(maxlen=120)
        self.last_publish_ns = 0
        self.last_result_receipt_ns = 0
        # Temporal filtering is off by default. CPU helpers remain available for
        # reference calls; the live GPU path validates its own supported options.
        self.prefilter = (
            preprocessing.TemporalPrefilter(
                {"left": rect["masks"][0], "right": rect["masks"][1]},
                int(getattr(args, "prefilter_max_gap_ms", 100.0) * 1e6),
            )
            if getattr(args, "temporal_prefilter", False)
            else None
        )
        scale = getattr(args, "input_scale", 1.0)
        self.scaler = preprocessing.AreaScaler(scale) if scale != 1.0 else None
        self.edge = (
            dict(
                k=getattr(args, "depth_edge_k", 3),
                tau=getattr(args, "depth_edge_tau", 0.05),
                isolated_only=bool(getattr(args, "depth_edge_isolated_only", False)),
            )
            if getattr(args, "depth_edge_filter", False)
            else None
        )
        # Range of the published depth. Explicit (not filtered_depth's own .2/6 defaults) so the
        # live cloud can reach 10 m while the archived study scripts keep their 6 m range.
        self.depth_near = float(getattr(args, "depth_near", 0.2))
        self.depth_far = float(getattr(args, "depth_far", 10.0))

    def start(self):
        for worker in [*self.receivers, *self.workers]:
            worker.start()

    def fail(self, message):
        with self.lock:
            if self.error is None:
                self.error = message
        stage("ERROR", message=message)
        self.stop_event.set()
        self.mailbox.close()
        self.early_images.close()
        for slot in self.previews.values():
            slot.close()
        for receiver in self.receivers:
            receiver.close_own_socket()

    def publish_early_images(self):
        """Publish an owning image off the stereo inference thread; never queue old images."""
        try:
            while not self.stop_event.is_set():
                item = self.early_images.take()
                if item is not None:
                    pair, image = item
                    if self.mailbox.is_current_generation(pair):
                        self.publish_early_image(int(pair.left.stamp_ns), image)
        except Exception as exc:
            self.fail(f"image publisher: {type(exc).__name__}: {exc}")

    def infer(self):
        predictor = None
        try:
            pair = self.mailbox.take(self.args.input_timeout)
            if pair is None:
                if not self.stop_event.is_set():
                    self.fail("No stereo input; model not loaded")
                return
            del pair  # do not retain old data throughout model initialization
            predictor = self.factory(self.args.root)
            # Preserve snapshot/ACK ownership while allowing both camera readers
            # and the inference thread to progress during each pixel copy.
            self.recorder.copy_pixels = predictor.backend.copy_camera_buffer
            if not self.args.gpu_pipeline:
                raise ValueError("Cropped input requires CUDA preparation")
            expected_wh = (640, 288)
            if tuple(getattr(predictor, "input_wh", preprocessing.NATIVE_WH)) != expected_wh:
                # Reject any engine whose input does not match the fixed cropped grid.
                input_scale = self.scaler.scale if self.scaler is not None else 1.0
                actual_wh = tuple(getattr(predictor, "input_wh", preprocessing.NATIVE_WH))
                self.fail(
                    f"--input-scale {input_scale}: predictor input "
                    f"{actual_wh} != required {expected_wh}; "
                    "a matching engine must be built and validated first"
                )
                return
            gpu = None
            if getattr(self.args, "gpu_pipeline", False):
                gpu_module = load_module(
                    "gpu_pipeline_live", Path(__file__).with_name("gpu_pipeline.py")
                )
                gpu = gpu_module.GpuPipeline(
                    predictor,
                    self.rect,
                    self.recorder,
                    self.args,
                    geometry,
                    verify_acceptance=False,
                )
                if getattr(self.args, "cuda_threshold_map", False):
                    self.threshold_controller.configure(predictor.runner)
                    gpu.map_controller = self.threshold_controller
                if self.args.fusion_inputs:
                    predictor.runner.enable_gpu_fusion_outputs()
                    # Publish this exact selected pair's rectified/cropped image
                    # before stereo inference. Depth retains the same timestamp.
                    if getattr(self.args, "parallel_fusion_inputs", True):
                        if self.async_images:
                            gpu.image_ready = lambda pair, image: self.early_images.put(
                                (pair, image)
                            )
                        else:
                            gpu.image_ready = lambda pair, image: (
                                self.publish_early_image(int(pair.left.stamp_ns), image)
                                if self.mailbox.is_current_generation(pair)
                                else None
                            )
                    process_gpu = gpu.process

                    def process_with_fusion(pair):
                        result, metric = process_gpu(pair)
                        return (
                            *result,
                            predictor.runner.gpu_fusion_depth(),
                            predictor.runner.gpu_fusion_bgr(),
                        ), metric

                    gpu.process = process_with_fusion
            with self.lock:
                self.loaded = True
            while not self.stop_event.is_set():
                pair = self.mailbox.take(self.args.input_timeout)
                if pair is None:
                    if not self.stop_event.is_set():
                        self.fail("Stereo source stalled; no old result republished")
                    return
                # The preprocess stages are passed positionally only when at least one is enabled,
                # so an all-off configuration still matches the pre-existing 5-argument form.
                # near/far are always passed by keyword: they come from --depth-near/--depth-far.
                extra = (
                    (self.prefilter, self.scaler, self.edge)
                    if (
                        self.prefilter is not None
                        or self.scaler is not None
                        or self.edge is not None
                    )
                    else ()
                )
                if gpu is not None:
                    result, metric = gpu.process(pair)
                    if self.prefilter is not None:
                        self.prefilter.counts[metric["prefilter"]] += 1
                else:
                    result, metric = process_pair(
                        pair,
                        self.rect,
                        self.recorder,
                        predictor,
                        self.args.point_stride,
                        *extra,
                        near=self.depth_near,
                        far=self.depth_far,
                        native_depth=getattr(self.args, "native_depth", False),
                    )
                if not self.mailbox.is_current_generation(pair):
                    with self.lock:
                        self.counts["reset_results_dropped"] += 1
                    continue
                publish_start = time.monotonic_ns()
                published = self.publish_result(pair, *result)
                end = time.monotonic_ns()
                if published:
                    metric.update(published)
                metric["publication_ms"] = (end - publish_start) / 1e6
                metric["receipt_to_publish_s"] = (end - pair.oldest_receipt_ns) / 1e9
                with self.lock:
                    metric["output_hz"] = (
                        1e9 / (end - self.last_publish_ns) if self.last_publish_ns else None
                    )
                    self.last_publish_ns = end
                    self.last_result_receipt_ns = pair.oldest_receipt_ns
                    self.counts["results_published"] += 1
                    self.metrics.append(metric)
                stage("FRAME_PUBLISHED", **metric)
        except Exception as exc:
            if not self.stop_event.is_set():
                self.fail(f"inference: {type(exc).__name__}: {exc}")
        finally:
            if predictor is not None and hasattr(predictor, "close"):
                try:
                    predictor.close()
                except Exception as exc:
                    self.fail(f"predictor close: {type(exc).__name__}: {exc}")

    def preview(self):
        period = 1.0 / self.args.raw_hz
        try:
            while not self.stop_event.is_set():
                start = time.monotonic()
                for eye, slot in self.previews.items():
                    frame = slot.take(0)
                    if frame is None or time.monotonic_ns() - frame.received_ns >= int(
                        self.args.max_pair_age * 1e9
                    ):
                        continue
                    image = geometry.nv12_bgr(frame, self.recorder)
                    if self.stop_event.is_set():
                        return
                    self.publish_raw(eye, frame, image)
                    with self.lock:
                        self.counts["raw_" + eye + "_published"] += 1
                self.stop_event.wait(max(0.0, period - (time.monotonic() - start)))
        except Exception as exc:
            if not self.stop_event.is_set():
                self.fail(f"raw preview: {type(exc).__name__}: {exc}")

    def status(self):
        now = time.monotonic_ns()
        elapsed = (now - self.started_ns) / 1e9
        ages = {
            r.eye: (now - r.received_ns) / 1e9 if r.received_ns else None for r in self.receivers
        }
        with self.lock:
            metrics, counts = list(self.metrics), dict(self.counts)
            result = dict(
                error=self.error,
                model_loaded=self.loaded,
                counts=counts,
                last_result=metrics[-1] if metrics else None,
                publication_hz={
                    k: v / elapsed for k, v in counts.items() if k.endswith("published")
                },
            )
        result.update(
            elapsed_s=elapsed,
            camera_receipt_age_s=ages,
            stalled_eyes=[
                e for e, age in ages.items() if age is None or age > self.args.max_pair_age
            ],
            camera_hz={r.eye: r.frames / elapsed for r in self.receivers},
            reconnects={r.eye: r.reconnects for r in self.receivers},
            queues=self.mailbox.status(),
            preview_overwritten={e: s.overwritten for e, s in self.previews.items()},
            last_result_receipt_age_s=(
                (now - self.last_result_receipt_ns) / 1e9 if self.last_result_receipt_ns else None
            ),
            last_publish_age_s=(now - self.last_publish_ns) / 1e9 if self.last_publish_ns else None,
            depth_range=[self.depth_near, self.depth_far],
            latency_ms={
                k: dict(
                    p50=float(np.percentile([m[k] for m in metrics], 50)),
                    p95=float(np.percentile([m[k] for m in metrics], 95)),
                )
                for k in (
                    "rectification_ms",
                    "inference_ms",
                    "geometry_ms",
                    "publication_ms",
                    "gridmap_ms",
                )
                if metrics and k in metrics[-1]
            },
            age_note="monotonic receipt age, not measured exposure latency",
            no_motion_compensation=True,
        )
        if metrics:
            result["latency_sample_frames"] = len(metrics)
            receipt_ms = [m["receipt_to_publish_s"] * 1000 for m in metrics]
            result["latency_ms"]["receipt_to_publish"] = dict(
                p50=float(np.percentile(receipt_ms, 50)), p95=float(np.percentile(receipt_ms, 95))
            )
            if all("gpu_stage_ms" in m for m in metrics):
                result["gpu_latency_ms"] = {
                    k: dict(
                        p50=float(
                            np.percentile(
                                [m["gpu_stage_ms"][k] for m in metrics if k in m["gpu_stage_ms"]],
                                50,
                            )
                        ),
                        p95=float(
                            np.percentile(
                                [m["gpu_stage_ms"][k] for m in metrics if k in m["gpu_stage_ms"]],
                                95,
                            )
                        ),
                    )
                    for k in metrics[-1]["gpu_stage_ms"]
                }
        if self.prefilter is not None or self.scaler is not None or self.edge is not None:
            result["preprocess"] = dict(
                depth_edge_filter=(
                    dict(
                        k=self.edge["k"],
                        tau=self.edge["tau"],
                        isolated_only=self.edge["isolated_only"],
                    )
                    if self.edge is not None
                    else None
                ),
                edge_filtered_pixels_p50=(
                    float(np.percentile([m["edge_filtered_pixels"] for m in metrics], 50))
                    if self.edge is not None and metrics
                    else None
                ),
                temporal_prefilter=self.prefilter.status() if self.prefilter is not None else None,
                input_scale=self.scaler.scale if self.scaler is not None else 1.0,
                model_input_wh=[640, 288],
                crop_roi_xywh=[0, 192, 640, 288],
                preprocess_ms=(
                    dict(
                        p50=float(np.percentile([m["preprocess_ms"] for m in metrics], 50)),
                        p95=float(np.percentile([m["preprocess_ms"] for m in metrics], 95)),
                    )
                    if metrics and "preprocess_ms" in metrics[-1]
                    else None
                ),
            )
        if getattr(self.args, "gridmap", False):
            result["gridmap"] = dict(
                resolution=self.args.gridmap_resolution,
                extent=[
                    self.args.gridmap_x_min,
                    self.args.gridmap_x_max,
                    self.args.gridmap_y_min,
                    self.args.gridmap_y_max,
                ],
                z_range=[self.args.gridmap_z_min, self.args.gridmap_z_max],
                frame=geometry.GRID_FRAME,
                occupied=metrics[-1].get("grid_occupied") if metrics else None,
                cells=metrics[-1].get("grid_cells") if metrics else None,
            )
            if getattr(self.args, "elevation_map", False):
                result["gridmap"]["layers"] = ["elevation", "height_above_ground"]
                result["gridmap"]["elevation_cells"] = (
                    metrics[-1].get("elevation_cells") if metrics else None
                )
            if getattr(self.args, "grid_ground_filter", False):
                result["gridmap"]["z_range"] = None
                result["gridmap"]["ground_relative_height"] = [
                    self.args.grid_obstacle_min_height,
                    self.args.grid_obstacle_max_height,
                ]
                result["gridmap"]["ground_frame"] = self.args.grid_ground_frame
                if metrics:
                    result["gridmap"]["ground_z"] = metrics[-1].get("ground_z")
                    result["gridmap"]["skipped_tf"] = metrics[-1].get("gridmap_skipped_tf", False)
                    result["gridmap"]["tf_error"] = metrics[-1].get("gridmap_tf_error")
        return result

    def stop(self):
        self.stop_event.set()
        self.mailbox.close()
        self.early_images.close()
        for slot in self.previews.values():
            slot.close()
        for receiver in self.receivers:
            receiver.close_own_socket()
        deadline = time.monotonic() + self.args.shutdown_timeout
        for worker in [*self.receivers, *self.workers]:
            if worker.ident is not None:
                worker.join(max(0.0, deadline - time.monotonic()))
        return [w.name for w in [*self.receivers, *self.workers] if w.is_alive()]


def set_stamp(header, ns, frame):
    if not isinstance(ns, int) or not 0 <= ns <= 2147483647999999999:
        raise ValueError("Invalid ROS timestamp")
    header.stamp.sec, header.stamp.nanosec = divmod(ns, 10**9)
    header.frame_id = frame


def create_ros_node(args, rect, recorder, factory=predictor_factory):
    """Create publishers and TF bindings after runtime configuration is validated."""
    # Delayed ROS imports keep CPU tests/preflight genuinely independent.
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image, CompressedImage, CameraInfo, PointCloud2, PointField
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import String
    from geometry_msgs.msg import TransformStamped
    from tf2_ros import StaticTransformBroadcaster

    class StereoNode(Node):
        def __init__(self):
            super().__init__("open_perception")
            qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.pubs = {}
            mode = getattr(args, "preview_mode", "none")
            self.preview_streams = (
                set()
                if mode == "none"
                else (
                    {("input", "left")}
                    if mode == "left"
                    else (
                        {("raw", eye) for eye in ("left", "right")}
                        if mode == "raw-stereo"
                        else (
                            {("input", eye) for eye in ("left", "right")}
                            if mode == "input-stereo"
                            else {
                                (kind, eye)
                                for kind in ("raw", "input")
                                for eye in ("left", "right")
                            }
                        )
                    )
                )
            )
            for kind, eye in sorted(self.preview_streams):
                for suffix, cls in [
                    ("image/compressed", CompressedImage),
                    ("camera_info", CameraInfo),
                ]:
                    key = f"{kind}/{eye}/{suffix}"
                    self.pubs[key] = self.create_publisher(cls, NAMESPACE + "/" + key, qos)
                if kind == "input":
                    key = f"{kind}/{eye}/image"
                    self.pubs[key] = self.create_publisher(Image, NAMESPACE + "/" + key, qos)
            self.points = (
                self.create_publisher(PointCloud2, NAMESPACE + "/points", qos)
                if args.publish_points
                else None
            )
            self.fusion_image = self.fusion_depth = None
            if getattr(args, "fusion_inputs", False):
                self.fusion_image = self.create_publisher(Image, NAMESPACE + "/image", qos)
                self.fusion_depth = self.create_publisher(Image, NAMESPACE + "/depth", qos)
                camera_qos = QoSProfile(
                    history=HistoryPolicy.KEEP_LAST,
                    depth=1,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                )
                self.fusion_info = self.create_publisher(
                    CameraInfo, NAMESPACE + "/camera_info", camera_qos
                )
                info = CameraInfo()
                set_stamp(info.header, 0, geometry.RECT_FRAMES["left"])
                info.width, info.height = 640, 288
                info.distortion_model = "plumb_bob"
                info.d = [0.0] * 5
                projection = rect["projections"][0].copy()
                projection[:2, :] *= 0.625
                projection[1, 2] -= 192.0
                info.k = projection[:, :3].reshape(-1).tolist()
                info.r = np.eye(3, dtype=np.float64).reshape(-1).tolist()
                info.p = projection.reshape(-1).tolist()
                self.fusion_camera_info = info
                self.fusion_info.publish(info)

            self.grid = (
                self.create_publisher(OccupancyGrid, NAMESPACE + "/occupancy_grid", qos)
                if args.gridmap
                else None
            )
            self.diag = self.create_publisher(String, NAMESPACE + "/diagnostics", qos)
            self.elevation = None
            if getattr(args, "elevation_map", False):
                from grid_map_msgs.msg import GridMap

                self.elevation_module = load_module(
                    "grid_elevation", Path(__file__).with_name("grid_elevation.py")
                )
                self.elevation = self.create_publisher(GridMap, NAMESPACE + "/grid_map", qos)
                self.elevation_points = self.create_publisher(
                    PointCloud2, NAMESPACE + "/elevation_points", qos
                )
            self.ground_filter = None
            if args.gridmap and getattr(args, "grid_ground_filter", False):
                from tf2_ros import Buffer, TransformListener

                ground_module = load_module(
                    "grid_ground", Path(__file__).with_name("grid_ground.py")
                )
                self.ground_module = ground_module
                self.ground_filter = ground_module.GroundHeightFilter(
                    args.grid_obstacle_min_height,
                    args.grid_obstacle_max_height,
                    args.grid_ground_window,
                )
                self.height_tf = Buffer()
                self.height_listener = TransformListener(self.height_tf, self)
            self.tf = StaticTransformBroadcaster(self)
            transforms = []
            for parent, child, rotation, translation in geometry.frame_transforms(
                rect, anchor=args.tf_anchor
            ):
                msg = TransformStamped()
                set_stamp(msg.header, 0, parent)
                msg.child_frame_id = child
                q = geometry.rotation_to_quaternion(rotation)
                (
                    msg.transform.rotation.x,
                    msg.transform.rotation.y,
                    msg.transform.rotation.z,
                    msg.transform.rotation.w,
                ) = map(float, q)
                (
                    msg.transform.translation.x,
                    msg.transform.translation.y,
                    msg.transform.translation.z,
                ) = map(float, translation)
                transforms.append(msg)
            self.tf.sendTransform(transforms)
            self.last_infos = {}
            self.info_lock = threading.Lock()
            self.pipeline = LivePipeline(args, rect, recorder, self.raw, self.result, factory)
            self.timer = self.create_timer(1.0, self.status)
            self.pipeline.publish_early_image = self.publish_fusion_image
            self.threshold_controller = None
            if args.cuda_threshold_map:
                module = load_module(
                    "cuda_threshold_ipc_live", Path(__file__).with_name("threshold_map_ipc.py")
                )
                controller = module.ThresholdMapIpc
                self.threshold_controller = controller(self, args, geometry.RECT_FRAMES["left"])
                self.pipeline.threshold_controller = self.threshold_controller
            self.pipeline.start()

        def images(self, kind, eye, ns, bgr):
            if (kind, eye) not in self.preview_streams:
                return
            bgr, info_fields = preview_image_and_info(rect, kind, eye, bgr)
            frame = (geometry.RAW_FRAMES if kind == "raw" else geometry.RECT_FRAMES)[eye]
            prefix = f"{kind}/{eye}/"
            if kind == "input" and self.pubs[prefix + "image"].get_subscription_count():
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                msg = Image()
                set_stamp(msg.header, ns, frame)
                msg.height, msg.width = rgb.shape[:2]
                msg.encoding = "rgb8"
                # array.array('B') is the only value the generated data setter accepts without
                # walking every
                # element in an all() assertion under __debug__ (bytes costs ~100 ms on a 687 KB
                # cloud).
                msg.is_bigendian = False
                msg.step = msg.width * 3
                msg.data = array.array("B", rgb.tobytes())
                self.pubs[prefix + "image"].publish(msg)
            ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            jpeg = CompressedImage()
            set_stamp(jpeg.header, ns, frame)
            jpeg.format = "rgb8; jpeg compressed bgr8"
            jpeg.data = array.array("B", encoded.tobytes())
            self.pubs[prefix + "image/compressed"].publish(jpeg)
            info = CameraInfo()
            set_stamp(info.header, ns, frame)
            for key, value in info_fields.items():
                setattr(info, key, value)
            self.pubs[prefix + "camera_info"].publish(info)
            with self.info_lock:
                self.last_infos[prefix + "camera_info"] = info

        def raw(self, eye, frame, image):
            self.images("raw", eye, int(frame.stamp_ns), image)

        def result(self, pair, left, right, points, fusion_depth=None, fusion_bgr=None):
            # Both model images and cloud use left acquisition reference; right stamp in
            # diagnostics.
            ns = int(pair.left.stamp_ns)
            self.images("input", "left", ns, left)
            self.images("input", "right", ns, right)
            if self.points is not None:
                msg = PointCloud2()
                set_stamp(msg.header, ns, geometry.RECT_FRAMES["left"])
                msg.height, msg.width = 1, len(points)
                msg.fields = [
                    PointField(name=n, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(("x", "y", "z", "rgb"))
                ]
                msg.is_bigendian = False
                msg.is_dense = True
                msg.point_step, msg.row_step = 16, len(points) * 16
                # see images(): array.array is the setter fast path
                msg.data = array.array("B", points.tobytes())
                self.points.publish(msg)
            if fusion_depth is not None and fusion_bgr is not None:
                if not args.parallel_fusion_inputs:
                    self.publish_fusion_image(ns, fusion_bgr)
                self.publish_fusion_depth(ns, fusion_depth)
            if self.grid is None:
                return None
            # Same points as the cloud above, so grid and cloud always agree.
            start = time.monotonic_ns()
            grid_points = points
            height_metrics = {}
            if self.ground_filter is not None:
                from rclpy.time import Time
                from tf2_ros import TransformException

                try:
                    transform = self.height_tf.lookup_transform(
                        args.grid_ground_frame, geometry.RECT_FRAMES["left"], Time(nanoseconds=ns)
                    )
                except TransformException as error:
                    # Never use latest TF or camera-height fallback for this image.
                    return dict(
                        gridmap_skipped_tf=True,
                        gridmap_tf_error=str(error),
                        gridmap_ms=(time.monotonic_ns() - start) / 1e6,
                    )
                q = transform.transform.rotation
                t = transform.transform.translation
                rotation = self.ground_module.quaternion_matrix(q.x, q.y, q.z, q.w)
                grid_points, height_metrics = self.ground_filter.apply(
                    points, rotation, [t.x, t.y, t.z]
                )
                height_metrics["ground_reference_frame"] = args.grid_ground_frame
            width, height, origin, data, occupied = geometry.build_occupancy_grid(
                grid_points,
                args.gridmap_resolution,
                args.gridmap_x_min,
                args.gridmap_x_max,
                args.gridmap_y_min,
                args.gridmap_y_max,
                args.gridmap_z_min,
                args.gridmap_z_max,
                height_filtered=self.ground_filter is not None,
            )
            grid = OccupancyGrid()
            set_stamp(grid.header, ns, geometry.GRID_FRAME)
            grid.info.resolution = float(args.gridmap_resolution)
            grid.info.width, grid.info.height = width, height
            grid.info.origin.position.x, grid.info.origin.position.y = origin
            grid.info.origin.position.z = 0.0
            grid.info.origin.orientation.w = 1.0  # grid frame axes are already the message axes
            # int8 grid: the setter requires typecode 'b' here
            grid.data = array.array("b", data.ravel().tobytes())
            self.grid.publish(grid)
            if self.elevation is not None:
                layers = self.elevation_module.build_layers(
                    points,
                    rotation,
                    [t.x, t.y, t.z],
                    height_metrics["ground_z"],
                    args.gridmap_resolution,
                    args.gridmap_x_min,
                    args.gridmap_x_max,
                    args.gridmap_y_min,
                    args.gridmap_y_max,
                    maximum=args.grid_obstacle_max_height,
                )
                elevation = self.elevation_module.build_message(
                    grid.header,
                    layers,
                    args.gridmap_resolution,
                    args.gridmap_x_min,
                    args.gridmap_y_min,
                )
                self.elevation.publish(elevation)
                surface = self.elevation_module.surface_points(
                    layers,
                    args.gridmap_resolution,
                    args.gridmap_x_min,
                    args.gridmap_y_min,
                    args.grid_obstacle_max_height,
                )
                surface_msg = PointCloud2()
                surface_msg.header = grid.header
                surface_msg.height, surface_msg.width = 1, len(surface)
                surface_msg.fields = [
                    PointField(name=n, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(("x", "y", "z", "rgb"))
                ]
                surface_msg.is_bigendian = False
                surface_msg.is_dense = True
                surface_msg.point_step, surface_msg.row_step = 16, len(surface) * 16
                surface_msg.data = array.array("B", surface.tobytes())
                self.elevation_points.publish(surface_msg)
                height_metrics["elevation_cells"] = int(np.isfinite(layers["elevation"]).sum())
            return dict(
                gridmap_ms=(time.monotonic_ns() - start) / 1e6,
                grid_cells=width * height,
                grid_occupied=occupied,
                **height_metrics,
            )

        def publish_fusion_image(self, ns, bgr):
            if bgr.shape != (288, 640, 3) or bgr.dtype != np.uint8:
                raise ValueError("FFS fusion image must be 640x288 BGR8")
            image = Image()
            set_stamp(image.header, ns, geometry.RECT_FRAMES["left"])
            image.height, image.width = 288, 640
            image.encoding = "bgr8"
            image.is_bigendian = False
            image.step = 640 * 3
            image.data = array.array("B", bgr.tobytes())
            self.fusion_image.publish(image)
            stage("EARLY_IMAGE_PUBLISHED", left_stamp_ns=ns)

        def publish_fusion_depth(self, ns, depth):
            if depth.shape != (288, 640) or depth.dtype != np.float32:
                raise ValueError("FFS fusion depth must be 640x288 float32")
            depth_msg = Image()
            set_stamp(depth_msg.header, ns, geometry.RECT_FRAMES["left"])
            depth_msg.height, depth_msg.width = 288, 640
            depth_msg.encoding = "32FC1"
            depth_msg.is_bigendian = False
            depth_msg.step = 640 * 4
            depth_msg.data = array.array("B", depth.tobytes())
            self.fusion_depth.publish(depth_msg)

        def status(self):
            if self.fusion_image is not None:
                self.fusion_info.publish(self.fusion_camera_info)
            data = self.pipeline.status()
            msg = String()
            msg.data = json.dumps(data, allow_nan=False)
            self.diag.publish(msg)
            stage("STATUS", **data)
            # Periodic info with original stamp, not fake current acquisition time.
            with self.info_lock:
                infos = list(self.last_infos.items())
            for key, info in infos:
                self.pubs[key].publish(info)
            if data["error"]:
                raise RuntimeError(data["error"])

    return StereoNode()


def parser():
    """Build the CLI without initializing camera, ROS or GPU resources."""
    return live_options.build_parser(geometry, preprocessing, __doc__)


def ensure_memory_supervisor(root):
    """Run the same node under memory supervision, without a user-facing wrapper."""
    if os.environ.get("FFS_PROCESS_GUARD_PID") == str(os.getppid()):
        return
    root = Path(root).resolve()
    log_dir = Path(os.environ.get("FFS_LOG_DIR", str(root / "logs")))
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"live_guard_{time.time_ns()}_{os.getpid()}.jsonl"
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(root / "tools/process_guard.py"),
            "--output",
            str(log),
            "--start-min-kib",
            "3670016",
            "--floor-kib",
            "1572864",
            "--timeout-seconds",
            "0",
            "--memory-only",
            "--",
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ],
    )


def main(argv=None):
    argument_parser = parser()
    args, ros_args = argument_parser.parse_known_args(argv)
    if args.cuda_map_ipc != args.cuda_threshold_map:
        argument_parser.error("GPU threshold mapping and IPC must be enabled or disabled together")
    if args.cuda_threshold_map:
        interval = float(os.environ.get("FFS_THRESHOLD_GIL_INTERVAL", "0.001"))
        if not 0.0001 <= interval <= 0.05:
            argument_parser.error("FFS_THRESHOLD_GIL_INTERVAL must be 0.0001..0.05 seconds")
        sys.setswitchinterval(interval)
        stage("CUDA_THRESHOLD_SCHEDULING", gil_interval_seconds=interval)
    if args.cuda_threshold_map and (
        args.cuda_map_frame not in ("base_link", "body_zup")
        or args.gridmap
        or args.elevation_map
        or args.grid_ground_window != 5
        or args.depth_near != 0.2
        or args.depth_far != 10
    ):
        argument_parser.error(
            "CUDA threshold candidate requires no legacy grid publisher, window 5 and depth range 0.2..10 m"
        )
    if (
        not np.isfinite(args.grid_obstacle_min_height)
        or not np.isfinite(args.grid_obstacle_max_height)
        or not 0 <= args.grid_obstacle_min_height < args.grid_obstacle_max_height
        or not 1 <= args.grid_ground_window <= 31
        or not args.grid_ground_frame
    ):
        argument_parser.error("Invalid ground-relative obstacle height/window/frame")
    if ros_args and ros_args[0] != "--ros-args":
        argument_parser.error("Unknown options (ROS options require --ros-args)")
    if (
        args.point_stride < 1
        or not 1 <= args.eye_queue <= 8
        or args.max_frame_bytes < 1
        or not 1 <= args.jpeg_quality <= 100
        or args.raw_hz > 2
        or any(
            not np.isfinite(v) or v <= 0
            for v in (
                args.pair_tolerance_ms,
                args.max_pair_age,
                args.input_timeout,
                args.shutdown_timeout,
                args.raw_hz,
                args.prefilter_max_gap_ms,
            )
        )
        or args.input_scale not in preprocessing.SUPPORTED_SCALES
        or not 0 < args.depth_edge_tau <= 0.5
        or not 0 <= args.cv2_threads <= 8
        or not (
            np.isfinite(args.depth_near)
            and np.isfinite(args.depth_far)
            and 0 < args.depth_near < args.depth_far
        )
    ):
        argument_parser.error(
            "Invalid bounded queue/rate/timeout/stride, unsupported --input-scale "
            "(tested: %s), --depth-edge-tau, "
            "--cv2-threads (0..8) or --depth-near/--depth-far (need 0 < near < far)"
            % (preprocessing.SUPPORTED_SCALES,)
        )
    if args.gridmap and not (
        np.isfinite(args.gridmap_resolution)
        and 0 < args.gridmap_resolution <= 1.0
        and args.gridmap_x_min < args.gridmap_x_max
        and args.gridmap_y_min < args.gridmap_y_max
        and args.gridmap_z_min < args.gridmap_z_max
    ):
        argument_parser.error(
            "Invalid --gridmap-resolution/extent (0<res<=1, min<max on every axis)"
        )
    if not (
        args.gpu_pipeline
        and args.native_depth
        and args.input_scale == 0.625
        and args.point_stride == 4
        and args.preview_mode == "none"
    ):
        argument_parser.error(
            "Cropped input requires CUDA, native depth, input scale .625, "
            "stride4 and preview none"
        )
    if args.elevation_map and not (args.gridmap and args.grid_ground_filter):
        argument_parser.error("--elevation-map requires --gridmap and --grid-ground-filter")
    if not args.preflight_only:
        ensure_memory_supervisor(args.root)
    # Limit CPU work for geometry setup and optional image operations.
    cv2.setNumThreads(args.cv2_threads)
    recorder = load_module("perception_camera_recorder", args.camera_source)
    recorder.MAX_IMAGE = min(recorder.MAX_IMAGE, args.max_frame_bytes)
    if os.environ.get("FFS_CAMERA_DEVICE") == "1":
        device_camera = load_module(
            "perception_device_camera", Path(__file__).with_name("camera") / "device_capture.py"
        )
        device_camera.install(recorder)
    roi = load_module("perception_camera_roi", Path(__file__).with_name("camera_roi.py"))
    roi.configure_recorder(
        recorder, args.camera_roi, geometry.RAW_WH, tuple(geometry.SOURCE_FRAMES.values())
    )
    rect = geometry.load_stereo_geometry(args.calibration, deployment=True)
    scaled_wh = (640, 288)
    stage(
        "PREFLIGHT_CPU_OK",
        raw_wh=geometry.RAW_WH,
        input_wh=scaled_wh,
        crop_roi_xywh=[0, 192, 640, 288],
        preprocess=dict(
            temporal_prefilter=args.temporal_prefilter,
            input_scale=args.input_scale,
            depth_edge_filter=args.depth_edge_filter,
            depth_edge_isolated_only=args.depth_edge_isolated_only,
        ),
        cv2_threads=args.cv2_threads,
        depth_range=[args.depth_near, args.depth_far],
        gridmap=(
            dict(
                enabled=args.gridmap,
                resolution=args.gridmap_resolution,
                extent=[
                    args.gridmap_x_min,
                    args.gridmap_x_max,
                    args.gridmap_y_min,
                    args.gridmap_y_max,
                ],
                z_range=(
                    None if args.grid_ground_filter else [args.gridmap_z_min, args.gridmap_z_max]
                ),
                ground_relative_height=(
                    [args.grid_obstacle_min_height, args.grid_obstacle_max_height]
                    if args.grid_ground_filter
                    else None
                ),
                ground_frame=args.grid_ground_frame if args.grid_ground_filter else None,
            )
            if args.gridmap
            else None
        ),
        fb=rect["fb"],
        recorder_sha256=geometry.sha256(args.camera_source),
        calibration_sha256=geometry.sha256(args.calibration),
        note="CPU geometry/source preflight only; engine validation belongs "
        "to predictor/build gate",
    )
    if args.preflight_only:
        return 0
    import rclpy
    from rclpy.executors import ExternalShutdownException

    from rclpy.signals import SignalHandlerOptions
    import signal

    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        raise KeyboardInterrupt

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)

    # Stop owned workers before closing the ROS context on Ctrl+C.
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    result = 0
    try:
        from functools import partial

        node = create_ros_node(
            args, rect, recorder, factory=partial(predictor_factory, model=args.stereo_model)
        )
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        # A signal raised inside a pybind call may surface as RuntimeError.
        if not stop_requested:
            stage("ERROR", message=str(exc))
            result = 1
    finally:
        if node is not None:
            alive = node.pipeline.stop()
            if alive:
                stage("OWN_THREADS_STILL_RUNNING", threads=alive)
                os._exit(2)  # Only this perception process; no pkill/service shutdown.
            if node.threshold_controller is not None:
                node.threshold_controller.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
