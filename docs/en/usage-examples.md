# open_perception usage examples

[Repository home](../../README.md) · [Stereo depth quickstart](getting-started.md)

## Contents

1. [Start the full pipeline](#1-start-the-full-pipeline)
2. [Switch stereo models](#2-switch-stereo-models)
3. [Run stereo with a color point cloud](#3-run-stereo-with-a-color-point-cloud)
4. [View maps and person markers](#4-view-maps-and-person-markers)
5. [Launch arguments](#5-launch-arguments)

## 1. Start the full pipeline

1. Verify stereo depth in [Getting started](getting-started.md), then stop the first launch. Reuse the workspace, both camera streams, measured calibration, and `CALIBRATION`. In a new shell, source the setup files again and set that variable to the absolute path inside the container. Full perception also needs a compatible YOLO engine and TF (ROS 2 coordinate transforms) from the robot. Follow your localization system's instructions. Do not move the robot just to verify perception.

   | Launch argument | What to enter |
   |---|---|
   | `fixed_frame` | For native closed-source localization, keep `base_link` and supply `map → base_link`. With open-source FAST-LIO, use `body_zup` and supply `camera_init → body_zup` plus a transform between `body_zup` and `base_link` |
   | `enable_mapping` | Keep the default `true` to run geometric mapping |
   | `enable_semantics` | Keep the default `true` to run YOLO |
   | `yolo_model` | The bundled engine is the default. To use an authorized, compatible replacement, pass its absolute path inside the container; see [YOLO model files](../../models/README.md) |

2. Confirm that the `base_link → stereo_head_front` camera mounting chain is available; see [Input interfaces](interfaces.md#2-input-interfaces). **Run inside `open-perception` with the environment loaded · repository root.** The command below uses closed-source localization. For FAST-LIO add `fixed_frame:=body_zup`. If you calibrated with a non-default crop offset, keep the same `roi_x` and `roi_y` as in the first run.

   ```bash
   test -r "$CALIBRATION" && ros2 launch open_perception_bringup perception.launch.py \
     calibration:="$CALIBRATION"
   ```

3. Stereo starts first. The readiness node checks for a rectified image, CameraInfo in the same frame, and TF; if they are not ready after 60 seconds by default, the launch exits. YOLO starts only after the check passes. Stereo computes the geometric map on the GPU, and a separate process publishes it. In a second container terminal with the environment loaded, run these checks from the repository root one at a time, pressing **Ctrl+C** between them. Expect a continuous map stream and segmentation images. If output is missing, see [runtime troubleshooting](faq.md#3-the-launch-waits-for-inputs-or-output-is-missing).

   ```bash
   ros2 topic hz /open_perception/grid_map
   ```

   ```bash
   ros2 topic hz /open_perception/yolo_seg_image
   ```

4. Press **Ctrl+C** in the launch terminal and wait for it to exit. To return to stereo-only, use the launch command in Getting started.

## 2. Switch stereo models

1. Press **Ctrl+C** and wait for the current launch to stop. The default FFS model uses `engines/feature_runner_fp16.engine` and `engines/post_runner_fp16.engine`; LAS2-H uses `engines/las2_h_fp16.engine`. Use engines compatible with the target Jetson/TensorRT environment and verify the applicable terms. An engine being present or loadable does not establish redistribution rights; see [Licenses and authorization scope](../../LICENSES.md).
2. Add `stereo_model:=las` to the stereo or full launch command without changing the other arguments. No rebuild is required. **Run in a container check shell with the environment loaded · repository root.** After the first processed frame, check that `last_result.stereo_model` is `las`; stop the check with **Ctrl+C**:

   ```bash
   ros2 topic echo /open_perception/diagnostics
   ```

3. Stop the launch and remove `stereo_model:=las` to restore FFS.

## 3. Run stereo with a color point cloud

1. Stop the current launch. Add `publish_points:=true` to the [first-run launch command](getting-started.md#5-launch-and-verify-stereo-depth). Leave mapping and semantics off; localization is not required.
2. **Run in a container check shell with the environment loaded · repository root.** Check for a continuous point cloud stream:

   ```bash
   ros2 topic hz /open_perception/points
   ```

3. In RViz or Foxglove, add a `PointCloud2` display and set the fixed frame to `open_perception_left_rect_optical_frame`. When done, stop the check and launch with **Ctrl+C**, then omit `publish_points:=true` to restore the first-run mode.

## 4. View maps and person markers

When running full perception, set the fixed frame in RViz or Foxglove to `fixed_frame` (`base_link` or `body_zup`). Add an `OccupancyGrid` display for `/open_perception/occupancy_grid` and a `MarkerArray` display for `/open_perception/person_markers`. Viewing `/open_perception/grid_map` requires a plugin or panel that supports `grid_map_msgs/msg/GridMap`. Person outlines require a valid detection and depth, and their center must fall inside the local grid. For more topics see [Output interfaces](interfaces.md#3-output-interfaces).

## 5. Launch arguments

Pass arguments as `name:=value` to [`perception.launch.py`](../../src/open_perception_bringup/launch/perception.launch.py). Default file paths resolve under the installed `open_perception_bringup` package share.

| Argument | Default | Purpose |
| --- | --- | --- |
| `stereo_model` | `ffs` | Select `las` or `ffs` on restart |
| `calibration` | `config/stereo_calibration.json` | Measured stereo calibration file. The bundled file is a format example |
| `fixed_frame` | `base_link` | Map and person-marker frame. Use `base_link` with closed-source localization, or `body_zup` with open-source localization, which makes `camera_init` the world frame |
| `params_file` | `config/perception.yaml` | YOLO node parameter file |
| `yolo_model` | `models/yolo26n-seg.engine` | TensorRT segmentation engine |
| `pair_tolerance_ms` | `1.0` | Left/right capture timestamp tolerance in milliseconds |
| `roi_x` / `roi_y` | `8` / `8` | Calibration ROI offsets in pixels, both non-negative and even |
| `publish_points` | `false` | Publish the color point cloud |
| `enable_semantics` | `true` | Start YOLO and publish semantic outputs |
| `enable_mapping` | `true` | Start the GPU geometric map and its publishing worker |

[`perception.yaml`](../../src/open_perception_bringup/config/perception.yaml) configures YOLO input and output topics and the tracker. The default launch disables YOLO's own geometric map. The stereo node configures the GPU geometric map.
