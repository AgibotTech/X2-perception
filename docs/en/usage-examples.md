# open_perception usage examples

## Contents

1. [Start the full pipeline](#1-start-the-full-pipeline)
2. [Switch to LAS2-H](#2-switch-to-las2-h)
3. [Run stereo depth and the color cloud](#3-run-stereo-depth-and-the-color-cloud)
4. [Check and visualize the output](#4-check-and-visualize-the-output)
5. [Launch arguments](#5-launch-arguments)

## 1. Start the full pipeline

### 1.1 Prerequisites

Complete all three items below first; without any one of them the output is not trustworthy:

1. **Container and workspace**: follow [Getting started](getting-started.md) to build the image, start the container, and run `bash container/build.sh` until it prints `Done.`
2. **Stereo calibration**: the bundled `config/stereo_calibration.json` is a format example, not a measurement from this robot. It runs, but depth scale and obstacle positions will be off. For first use, follow [Stereo camera calibration](../../tools/calibration/README.md) to capture a local calibration and pass `results/stereo_calibration.json` through `calibration:=`. Alternatively, replace the package file with your measured file and rebuild to omit the argument later.
3. **Localization (full pipeline only)**: the full launch needs the world-to-body transform and the `base_link → stereo_head_front` camera chain. Closed-source localization supplies `map → base_link`; open-source localization with `fixed_frame:=body_zup` supplies `camera_init → body_zup`. If the required inputs are not ready within 60 seconds, `wait_for_inputs` fails and shuts the launch down. The stereo-only pipeline in section 3 does not need localization.

### 1.2 Load the environment

The perception container does not load this workspace automatically. Load it once in every container terminal that starts perception or runs `ros2` checks; otherwise `open_perception_bringup` cannot be found. From the repository root (`pwd` must show the directory containing `container/`), run:

```bash
cd /home/agi/perception   # replace with the path where you placed this repository
pwd
source /opt/ros/humble/setup.bash
source install/setup.bash
```

If you just ran `bash container/build.sh`, open a new terminal or load again; the build script does not leave the environment in the current shell.

### 1.3 Start the FFS pipeline

Run one perception pipeline at a time. Enable the stereo camera and start the robot's built-in localization first. Replace the example calibration path with the path to your measured file inside the container.

```bash
CALIBRATION=/path/to/stereo_calibration.json
ros2 launch open_perception_bringup perception.launch.py calibration:="$CALIBRATION"
```

If you installed your measured calibration as the package default, you can omit `calibration:=`. GPU threshold mapping starts with the stereo node. The readiness check waits for rectified images, CameraInfo, and TF before starting YOLO. The color cloud is optional and starts disabled. Press **Ctrl+C** to stop and wait for the launch to exit before restarting.

### 1.4 Open-source localization (FAST-LIO)

With open-source SLAM, pass `fixed_frame:=body_zup`; the default `base_link` covers closed-source localization. The full open-source TF chain is `map → camera_init → body_zup`, and perception uses `camera_init → body_zup` for inter-frame history reframing.

```bash
ros2 launch open_perception_bringup perception.launch.py \
  fixed_frame:=body_zup \
  calibration:="$CALIBRATION"
```

## 2. Switch to LAS2-H

In the prepared shell, stop the current launch and run the following command. Model changes take effect at launch and reuse the same container and workspace. Only the selected stereo engine or engine pair is loaded.

```bash
ros2 launch open_perception_bringup perception.launch.py stereo_model:=las calibration:="$CALIBRATION"
```

Check `last_result.stereo_model` on `/open_perception/diagnostics` after the first processed frame.

## 3. Run stereo depth and the color cloud

Use this mode when you need rectified depth and the color point cloud from the camera and do not have localization. Replace `/path/to/stereo_calibration.json` with the container-visible path to your measured calibration. Omit the `calibration` argument if your measured file is installed at the default path.

```bash
ros2 launch open_perception_bringup perception.launch.py \
  calibration:=/path/to/stereo_calibration.json \
  enable_semantics:=false enable_mapping:=false publish_points:=true
```

Expect `/open_perception/depth` and `/open_perception/points`. For stereo-node development, `ros2 run open_perception_bringup stereo_node --stereo-model ffs` runs the standalone node with its CLI defaults. Use `--stereo-model las` to select LAS2-H. Use the launch examples for the ROS topic set described here.

## 4. Check and visualize the output

Open another terminal with `podman exec -it open-perception bash` on PC2. From the repository root inside the container, load both setup files and run each check separately. Stop each continuous command with **Ctrl+C** before starting the next one.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
```

```bash
ros2 topic hz /open_perception/depth
ros2 topic hz /open_perception/grid_map
ros2 topic hz /open_perception/yolo_seg_image
ros2 topic echo /open_perception/diagnostics
```

In full mode, expect continuing depth, map, and segmentation output once the corresponding inputs are ready. In depth-only mode, check `ros2 topic hz /open_perception/points` for the optional color cloud and skip the map and segmentation checks. The commands and topic names were checked against the launch file and node sources. [Missing or intermittent output](faq.md#3-the-launch-waits-for-inputs-or-output-is-missing)

In RViz or Foxglove, use `fixed_frame` for local map visualization (`base_link` with closed-source localization, `body_zup` with open-source localization). Add an OccupancyGrid display for `/open_perception/occupancy_grid` and a MarkerArray display for `/open_perception/person_markers`. Person outlines show the horizontal extent of visible depth points. They require both a person detection and valid depth. For the elevation map, use a plugin or panel that supports `grid_map_msgs/msg/GridMap`. For the depth-only color cloud, use a PointCloud2 display and set the fixed frame to `open_perception_left_rect_optical_frame`.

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
