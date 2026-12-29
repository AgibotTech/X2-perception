# Getting started with open_perception

[简体中文](../cn/getting-started.md) · [Repository home](../../README.md)

For your first run on an X2, check that the stereo cameras produce a continuous depth stream. This route needs both camera streams, measured calibration for this robot, and compatible stereo engines. It does not require localization or camera mounting TF, and it does not start mapping or YOLO. This guide does not provide an offline alternative for readers without a robot.

## Contents

1. [Check prerequisites](#1-check-prerequisites)
2. [Build and enter the container](#2-build-and-enter-the-container)
3. [Build the workspace](#3-build-the-workspace)
4. [Check the cameras and prepare calibration](#4-check-the-cameras-and-prepare-calibration)
5. [Launch and verify stereo depth](#5-launch-and-verify-stereo-depth)
6. [Stop and restore](#6-stop-and-restore)

> **Safety:** disable the native `perception` program that conflicts with this module before use; perception output
> must not be the sole basis for obstacle avoidance. See the [safety notice](../../README.md#3-safety-notice).

## 1. Check prerequisites

Prepare this repository on X2 PC2 as `agi`. Use matching AimDK 1.2 firmware and SDK. The robot environment supplies the camera HAL, DDS profile, and `aimdk_msgs`.

| Item | Target |
|---|---|
| Hardware and OS | Jetson Orin NX (aarch64), Ubuntu 22.04 |
| GPU runtime | CUDA 12.6, TensorRT 10.7 |
| ROS and Python | ROS 2 Humble, Python 3.10. The host at `/opt/ros/humble` must provide `grid_map_msgs` |
| Python GPU dependencies in the container | PyTorch 2.10.0 (CUDA 12.6), torchvision 0.25.0, Ultralytics 8.4.121 |
| Available host memory at launch (check `available` with `free -h` on the host) | At least 3.5 GiB |

Build the base image `localhost/agi/aimdk-dev:dev` using the “Develop in a Container” chapter. Building the perception image requires access to the system apt repositories and GPU wheel sources. The build script does not pull the base image automatically. The build verifies the SHA256 of each pinned wheel. See the [X2 AimDK site](https://x2-aimdk.agibot.com/) and [runtime package sources](../../runtime/README.md).

## 2. Build and enter the container

On the **PC2 host as `agi`**, open a terminal and change into the repository root (the directory that contains `container/`). Replace `/path/to/perception` below with the path where you placed this repository; otherwise the relative script paths will not resolve:

```bash
cd /path/to/perception
pwd
ls container/
```

After `pwd` matches and `container/` is present, build and run the fixed image path `localhost/agi/open-perception:640x288`:

```bash
bash container/build_image.sh
bash container/run.sh
podman exec -it open-perception bash
```

`container/build_image.sh` and `container/run.sh` use this same image path by default. If you intentionally use another tag, pass the same `IMAGE` value to both commands; do not mix image tags. `run.sh` removes any container with the same name (default `open-perception`) and recreates it, so files inside the container that are not on a mounted path are lost. When the container already exists and the mounts are unchanged, use `podman start open-perception` and `podman exec -it open-perception bash` instead; save in-container data before a rebuild.

The image defaults to `/home/agi`, but `run.sh` mounts the repository at the same absolute path as on the host and uses that as the working directory. The checkout does not have to be at `/home/agi/perception`. The container mounts the host ROS, CUDA, TensorRT, devices, and `/tmp` for the camera sockets. `run.sh` requires a readable `/home/agi/.aima/env/super_client.xml` on the host and mounts it at `/robot/software/entry/cfg/super_client.xml` as the DDS (ROS 2 communication) profile. The default container memory limit is 8 GiB. See [image build cache errors](faq.md#1-image-build-fails-at-the-cache-mount) if the build fails at the cache mount.

## 3. Build the workspace

Run the build **inside the container** and look for `Done.` before continuing. `JOBS` sets native build parallelism and defaults to 4.

```bash
bash container/build.sh
```

The build compiles the perception libraries and ROS messages and installs the nodes, parameters, launch files, and bundled engines. Prepare matching engines if the hardware or TensorRT version changes.

## 4. Check the cameras and prepare calibration

1. Use the instructions for your firmware to enable the left and right front head cameras. Keep the robot stationary and confirm that conflicting native `perception` and this project's perception nodes are stopped. This repository provides no commands to enable cameras or manage native services.
2. **Run inside `open-perception` · repository root.** Check that the two camera endpoints (Unix sockets) exist. An increasing `RAW pairs=` count during capture confirms that pairing is actually working.

   ```bash
   test -S /tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_left_rgb_image.sock &&
     test -S /tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_right_rgb_image.sock
   ```

3. If you already have a measured JSON for the same robot, cameras, and crop, skip capture and set `CALIBRATION` to its readable absolute path inside the container. Do not substitute the [bundled format example](../../src/open_perception_bringup/config/stereo_calibration.json). Otherwise, prepare a flat rectangular checkerboard and measure one square (excluding the white border). The capture volume needs at least 3 GiB of free disk space.

   | Capture argument | What to enter |
   |---|---|
   | `--corners` | Inner corner columns and rows, each at least 3 and unequal. For example, 6×5 squares give `5 4` |
   | `--board-mm` | Measured square edge, 20–100 mm. Replace the example `45` with your measurement |
   | `--seconds` | Capture duration, 30–600 seconds. Use `120` for the first capture |
   | `--output` | A directory that does not yet exist; the example sets it automatically |
   | `--roi` | Crop. Use the default `8 8 2048 1536` for a 2064×1552 buffer, or capture with `0 0 2048 1536` for a buffer already at 2048×1536 |

4. **Run in the same container · repository root.** This example runs without a preview. Move the checkerboard around the center and edges of both views, vary its distance and tilt, and hold each pose briefly so both cameras can see the whole board. Let capture finish rather than pressing Ctrl+C.

   ```bash
   CAPTURE="$PWD/tools/calibration/capture_$(date +%Y%m%d_%H%M%S)"
   bash tools/calibration/run.sh --corners 5 4 --board-mm 45 --seconds 120 \
     --no-preview --output "$CAPTURE"
   CALIBRATION="$CAPTURE/results/stereo_calibration.json"
   ```

5. Look for `Joint intrinsics + stereo result:` and `results/stereo_calibration.json`. Inspect the fitted baseline, reprojection error, and epipolar error in the accompanying `report.json`. Without preview, review the saved left/right PNGs in the capture directory. If the board is clipped or fitting fails, capture again in a new directory. See [stereo camera calibration](../../tools/calibration/README.md#2-capture-and-calibrate) for exact capture and fit thresholds. Passing these checks does not validate depth accuracy.

## 5. Launch and verify stereo depth

1. Load ROS 2 and the workspace in every launch or check shell. Check these launch parameters. An external calibration file does not require rebuilding.

   | Launch argument | What to enter |
   |---|---|
   | `calibration` | Readable absolute path inside the container to the measured JSON |
   | `roi_x` | Horizontal crop offset matching calibration for a 2064×1552 buffer, default `8`. A 2048×1536 buffer uses the whole image automatically |
   | `roi_y` | Vertical crop offset matching calibration for a 2064×1552 buffer, default `8`. A 2048×1536 buffer uses the whole image automatically |
   | `enable_semantics` | `false`, do not start YOLO |
   | `enable_mapping` | `false`, no maps. With semantics also disabled, the launch skips localization readiness checks |

2. **Run in the same container · repository root.** Reuse the `CALIBRATION` variable from capture; for an existing calibration or a new shell, set it to the actual path first. The default FFS model needs two compatible engines. For LAS2-H, see [Switch stereo models](usage-examples.md#2-switch-stereo-models).

   ```bash
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   test -r "$CALIBRATION" && ros2 launch open_perception_bringup perception.launch.py \
     calibration:="$CALIBRATION" enable_semantics:=false enable_mapping:=false
   ```

3. Leave the launch running. **Run on the PC2 host · any directory.** Open a second terminal and enter the container:

   ```bash
   podman exec -it open-perception bash
   ```

4. **Run in the second container shell · repository root.** Expect a sustained nonzero `average rate`. This confirms delivery, not calibration accuracy. Check depth scale against a stationary object at a known distance and inspect left/right rectification. If no data arrives, see [runtime troubleshooting](faq.md#3-the-launch-waits-for-inputs-or-output-is-missing).

   ```bash
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 topic hz /open_perception/depth
   ```

## 6. Stop and restore

1. Press **Ctrl+C** in the check terminal to stop sampling, then in the launch terminal and wait for perception to exit. Have the on-site operator restore any camera and native services changed for this session. Do not run native and repository perception at the same time.
2. If you started the container for this session and no longer need it, **run on the PC2 host · any directory**:

   ```bash
   podman stop open-perception
   ```

3. Next time, if the container is stopped and the mounts are unchanged, run `podman start open-perception` from the same location, then enter it, load the workspace, and launch as in section 5. If you relocate the checkout, retain your calibration, clear the old generated `build/`, `install/`, and `log/` directories at the new root, and rebuild the container and workspace. For maps or semantic output, proceed to the [full perception example](usage-examples.md#1-start-the-full-pipeline).
