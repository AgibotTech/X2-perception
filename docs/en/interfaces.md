# open_perception interfaces

## Contents

1. [Sensors used](#1-sensors-used)
2. [Input interfaces](#2-input-interfaces)
3. [Output interfaces](#3-output-interfaces)
- [Appendix: GPU pipeline and performance](#appendix-gpu-pipeline-and-performance)

## 1. Sensors used

| Sensor | Data source | Format and requirements |
| --- | --- | --- |
| X2 front head stereo camera (left and right) | Camera HAL via Unix sockets | Dual-plane, pitch-linear NV12 DMA-BUF. All modes need both streams. The default pairing tolerance is 1 ms. |

The socket paths are `/tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_{left,right}_rgb_image.sock`, with `left` and `right` for the corresponding cameras. [Camera capture and pairing](../../live/stereo_node.py)

The default 2048×1536 ROI starts at `(8, 8)` in a 2064×1552 buffer. A 2048×1536 input uses the full image. Use measured OpenCV fisheye calibration for the selected ROI. [Stereo calibration](../../tools/calibration/README.md)

## 2. Input interfaces

| Interface | Source | Purpose and conditions |
| --- | --- | --- |
| `/tf`, `/tf_static` | ROS TF | Full perception needs the localization world frame and the camera mounting chain. Closed-source localization supplies `map → base_link`; open-source localization supplies `camera_init → body_zup`. Both need `base_link → stereo_head_front`. Stereo-only operation can run without localization. |
| `/open_perception/image`, `/open_perception/camera_info` | Internal stereo node | The input readiness check and YOLO consume the rectified image and camera intrinsics. |
| `/open_perception/depth` | Internal stereo node | YOLO uses depth for semantic projection. |

[Input readiness](../../src/open_perception_bringup/scripts/wait_for_inputs) · [YOLO node](../../src/open_perception_bringup/open_perception/yolo_seg_node.py)

## 3. Output interfaces

Topic names below are the defaults. Image, depth, points, maps, person markers, and diagnostics use best-effort QoS. CameraInfo is reliable and transient-local. [Stereo publishers](../../live/stereo_node.py) · [Map publishers](../../live/threshold_map_ipc.py) · [Semantic publishers](../../src/open_perception_bringup/open_perception/yolo_seg_node.py) · [QoS profiles](../../src/open_perception_bringup/open_perception/qos_profiles.py)

| Topic | Message type | Content and condition |
| --- | --- | --- |
| `/open_perception/depth` | `sensor_msgs/msg/Image` | 640×288 `32FC1` depth in meters. Invalid pixels are NaN. |
| `/open_perception/image` | `sensor_msgs/msg/Image` | Rectified BGR image aligned with depth. |
| `/open_perception/camera_info` | `sensor_msgs/msg/CameraInfo` | Rectified, cropped camera intrinsics. |
| `/open_perception/points` | `sensor_msgs/msg/PointCloud2` | Color point cloud with `publish_points:=true`. |
| `/open_perception/grid_map` | `grid_map_msgs/msg/GridMap` | GPU map with `elevation`, `semantic`, `freespace`, and `dynamic` layers. The `semantic` layer comes from geometric thresholds (2 obstacle, 1 free, NaN unknown), not YOLO classes; `dynamic` is a placeholder. Dynamic and static obstacles are grouped by default. |
| `/open_perception/occupancy_grid` | `nav_msgs/msg/OccupancyGrid` | 2D view of the same map. Unknown is `-1`, free is `0`, and obstacle is `100`. Requires mapping. |
| `/open_perception/yolo_seg_image` | `sensor_msgs/msg/Image` | YOLO segmentation preview with semantics enabled. |
| `/open_perception/person_markers` | `visualization_msgs/msg/MarkerArray` | Depth-supported person outlines and tracking labels with semantics enabled. Outlines whose center falls outside the local grid are not published. |
| `/open_perception/diagnostics` | `std_msgs/msg/String` | Stereo status and timing JSON. `last_result.stereo_model` names the loaded model. |
| `/open_perception/grid_diagnostics` | `std_msgs/msg/String` | Mapping timings and shared-slot counters in JSON. Requires mapping. |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | Static transforms for the module's camera frames. |

Images, depth, and point clouds use `open_perception_left_rect_optical_frame` (right, down, forward). Maps and person markers use `fixed_frame` (`base_link` with closed-source localization, `body_zup` with open-source localization). [Camera frames](../../live/stereo_geometry.py)

See the [launch arguments in the usage examples](usage-examples.md#5-launch-arguments).

## Appendix GPU pipeline and performance

Each camera frame is copied to a dedicated CPU buffer, then uploaded for GPU rectification, cropping, stereo inference, depth, and sparse point-cloud computation. The depth-driven GPU threshold map hands off only its latest result to a separate ROS publishing process. TF reception runs in its own CPU process. It uses the latest available transforms without interpolation to the image timestamp. Images and depth retain the capture timestamp. YOLO runs in parallel. [GPU preprocessing and stereo outputs](../../live/gpu_pipeline.py) · [TF and map handoff](../../live/threshold_map_ipc.py)

The local map spans 8×8 m at 0.1 m per cell in `fixed_frame` and keeps 0.5 s of history. It counts points 0.10–1.6 m above the ground plane along the plane normal as obstacles. The GPU samples low points, fits a plane with RANSAC, and refines its inliers with least squares. The fit uses a maximum tilt of 25° and an inlier threshold of 3.5 cm. With too few inliers it falls back to a horizontal ground-height estimate. [CUDA threshold map](../../native/src/stereo/threshold_map.cu)

After fitting the global ground plane, the GPU threshold map fits local planes in 10×10-cell tiles (about 1 m by default). Each tile needs at least 32 points, with 95% within 2 cm of the plane and a slope no greater than 25°. Tiles consistent with the global ground serve as seeds. Adjacent tiles join only when the height difference at both ends of the shared edge is at most 3 cm. Mixed or sparse tiles can use a directly adjacent confirmed ground plane or fall back to the global plane. Obstacle height is measured from the resulting reference plane, so isolated platforms are not accepted directly as ground. The slope limit is a perception constraint, not a measure of robot mobility.

CUDA outlier filtering checks a 5×5 neighborhood on the stride-4 sampling grid. It removes isolated edge samples with fewer than three neighbors within `0.04 + 0.025 × depth` meters. This also can remove thin endpoints and small targets with few samples. [CUDA depth and cloud filter](../../native/src/stereo/gpu_cloud.cu)

Both models use 640×288 input, a maximum disparity of 192 pixels, and separate FP16 weights and engines. They share camera capture, calibration, cropping, disparity units, post-processing, mapping, and ROS outputs. [FFS engine report](../../engines/engine_report.json) · [LAS2-H engine manifest](../../engines/las2h_manifest.json)

| Model | Engine path | Map rate | Capture to grid receipt, median / P95 |
| --- | --- | --- | --- |
| LAS2-H | 4 iterations in one engine | 12.94 Hz | 154.9 / 186.7 ms |
| FFS | 8 iterations with a feature engine, CUDA group-wise correlation, and a post-processing engine | 5.40 Hz | 259.2 / 303.0 ms |

These reference measurements are from Jetson Orin NX with YOLO enabled and localization TF connected. Latency runs from the capture timestamp to occupancy grid receipt by a subscriber. Rates and latency vary with load.
