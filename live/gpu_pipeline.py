"""Fixed 640x288 CUDA pipeline from copied NV12 buffers to packed point clouds.

Rectification maps and camera geometry are uploaded once at setup. Per-frame
CPU work handles metadata, transport and publication. Temporal blending is off
by default; enabling it rejects frame gaps that would require optical flow.
"""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np


def options(args):
    return dict(
        near_m=args.depth_near,
        far_m=args.depth_far,
        stride=args.point_stride,
        edge_enabled=args.depth_edge_filter,
        edge_k=args.depth_edge_k,
        edge_tau=args.depth_edge_tau,
        isolated_only=args.depth_edge_isolated_only,
    )


def configure(predictor, rect, args):
    """Upload rectification maps, cropped masks and scaled intrinsics once."""
    if predictor.input_wh != (640, 288):
        raise ValueError("GPU path requires pinned cropped 640x288 engines")
    if (
        args.point_stride != 4
        or args.preview_mode != "none"
        or not args.native_depth
        or args.input_scale != 0.625
    ):
        raise ValueError("GPU path requires stride4, preview none, native depth, input scale .625")
    maps = []
    for i in (0, 1):
        mx, my = cv2.convertMaps(rect["maps"][2 * i], rect["maps"][2 * i + 1], cv2.CV_32FC1)
        maps.append(np.stack([mx, my], axis=-1))
    maps = np.ascontiguousarray(maps, np.float32)
    masks = np.ascontiguousarray(
        [
            cv2.resize(m.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)[192:480, :]
            for m in rect["masks"]
        ],
        np.uint8,
    )
    config = predictor.backend.GpuCloudConfig()
    projection = rect["projections"][0].copy()
    projection[:2] *= 0.625
    projection[1, 2] -= 192
    config.fx, config.fy, config.cx, config.cy = map(
        float, (projection[0, 0], projection[1, 1], projection[0, 2], projection[1, 2])
    )
    config.fb = float(rect["fb"] * 0.625)
    for key, value in options(args).items():
        setattr(config, key, value)
    predictor.runner.configure_gpu_cloud(maps, masks, config)


class GpuPipeline:
    """Validate paired NV12 payloads and dispatch the native CUDA cloud path."""

    def __init__(self, predictor, rect, recorder, args, geometry, *, verify_acceptance=True):
        if verify_acceptance:
            root = Path(args.root)
            acceptance = json.loads((root / "validation/gpu_acceptance.json").read_text())
            identity = hashlib.sha256(
                (root / "validation/native_identity.json").read_bytes()
            ).hexdigest()
            source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            if (
                acceptance.get("pass_all") is not True
                or acceptance.get("native_identity_sha256") != identity
                or acceptance.get("configuration") != options(args)
                or acceptance.get("pipeline_source_sha256") != source
                or acceptance.get("calibration_sha256") != geometry.CALIB_SHA
                or acceptance.get("calibration_report_sha256") != geometry.REPORT_SHA
            ):
                raise ValueError(
                    "GPU acceptance is missing, stale or for different geometry/options"
                )
        configure(predictor, rect, args)
        self.predictor, self.recorder, self.args, self.geometry = (
            predictor,
            recorder,
            args,
            geometry,
        )
        self.previous_ns = None
        self.image_ready = None
        self.map_controller = None

    def process(self, pair):
        """Return packed cloud records and per-stage timing for one stereo pair."""
        start = time.monotonic_ns()
        stamp = int(pair.left.stamp_ns)
        input_age_ms = (time.time_ns() - stamp) / 1e6
        policy = "passthrough_first"
        if self.previous_ns is not None:
            if stamp <= self.previous_ns:
                raise ValueError("GPU camera timestamps must increase")
            if (
                self.args.temporal_prefilter
                and stamp - self.previous_ns <= self.args.prefilter_max_gap_ms * 1e6
            ):
                raise ValueError(
                    "Temporal optical-flow blend required for short gap; GPU path refuses "
                    "instead of silently skipping it"
                )
            policy = "passthrough_gap"
        layouts = []
        for eye, frame in zip(("left", "right"), (pair.left, pair.right)):
            if self.recorder.validate_nv12(frame.meta) != (2048, 1536):
                raise ValueError("GPU NV12 dimensions mismatch")
            if (
                frame.meta.get("frame_id") != self.geometry.SOURCE_FRAMES[eye]
                or len(frame.pixels) != frame.meta["total_size"]
            ):
                raise ValueError("GPU NV12 camera identity/buffer mismatch")
            if not isinstance(frame.pixels, bytes) and not hasattr(frame.pixels, "device_pointer"):
                raise TypeError("GPU camera payload must be immutable bytes")
            y, uv = frame.meta["planes"]
            layouts.append([int(y["offset"]), int(y["pitch"]), int(uv["offset"]), int(uv["pitch"])])
        control_start = time.monotonic_ns()
        if self.map_controller is not None:
            self.map_controller.prepare(pair)
        native_start = time.monotonic_ns()
        device_inputs = all(
            hasattr(frame.pixels, "device_pointer") for frame in (pair.left, pair.right)
        )
        if device_inputs:
            packed = self.predictor.runner.infer_device_nv12_cloud(
                pair.left.pixels.device_pointer,
                pair.right.pixels.device_pointer,
                (
                    (lambda image: self.image_ready(pair, image))
                    if self.image_ready is not None
                    else None
                ),
            )
        elif self.image_ready is not None:
            packed = self.predictor.runner.infer_nv12_cloud_early(
                pair.left.pixels,
                layouts[0],
                pair.right.pixels,
                layouts[1],
                lambda image: self.image_ready(pair, image),
            )
        else:
            packed = self.predictor.runner.infer_nv12_cloud(
                pair.left.pixels, layouts[0], pair.right.pixels, layouts[1]
            )
        native_end = time.monotonic_ns()
        if packed is None:
            points = np.empty(0, self.geometry.POINT_DTYPE)
        else:
            points = packed.view(self.geometry.POINT_DTYPE).reshape(-1)
        self.previous_ns = stamp
        timings = dict(self.predictor.runner.last_timings_ms())
        if self.map_controller is not None:
            self.map_controller.publish(pair, timings)
        metric = dict(
            map_control_ms=(native_start - control_start) / 1e6,
            native_call_ms=(native_end - native_start) / 1e6,
            map_output_ms=(time.monotonic_ns() - native_end) / 1e6,
            map_handoff_skipped=getattr(self.map_controller, "handoff_skipped", 0),
            rectification_ms=timings["preprocess"],
            preprocess_ms=0.0,
            inference_ms=sum(timings[key] for key in self.predictor.inference_stages),
            geometry_ms=timings["geometry"],
            gpu_stage_ms=timings,
            host_total_ms=(time.monotonic_ns() - start) / 1e6,
            pair_wait_age_s=(start - pair.oldest_receipt_ns) / 1e9,
            input_age_at_start_ms=input_age_ms,
            capture_to_receive_ms=input_age_ms - (start - pair.left.received_ns) / 1e6,
            pair_assembly_ms=(pair.formed_ns - pair.oldest_receipt_ns) / 1e6,
            pair_ready_wait_ms=(start - pair.formed_ns) / 1e6,
            left_copy_ms=pair.left.copy_elapsed_ns / 1e6,
            right_copy_ms=pair.right.copy_elapsed_ns / 1e6,
            eye_receipt_delta_ms=abs(pair.left.received_ns - pair.right.received_ns) / 1e6,
            skew_ms=pair.skew_ms,
            left_stamp_ns=stamp,
            right_stamp_ns=int(pair.right.stamp_ns),
            points=len(points),
            depth_wh=[640, 288],
            crop_roi_xywh=[0, 192, 640, 288],
            execution=f"{self.predictor.model_key}_cuda_nv12_to_cloud",
            stereo_model=self.predictor.model_name,
            camera_backend="dma_cuda_snapshot" if device_inputs else "cpu_snapshot",
            prefilter=policy,
            edge_filtered_pixels=int(self.predictor.runner.gpu_removed()),
        )
        return (None, None, points), metric
