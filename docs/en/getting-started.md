# Getting started with open_perception

[Repository home](../../README.md)

## Contents

1. [Check prerequisites](#1-check-prerequisites)
2. [Build and enter the container](#2-build-and-enter-the-container)
3. [Dependencies and download sources](#3-dependencies-and-download-sources)
4. [Build the workspace](#4-build-the-workspace)
5. [Calibrate and launch perception](#5-calibrate-and-launch-perception)
6. [Re-enter or stop the container](#6-re-enter-or-stop-the-container)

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
| Available host memory at perception launch | At least 3.5 GiB |

Build the base image `localhost/agi/aimdk-dev:dev` using the “Develop in a Container” chapter. Building the perception image requires access to the system apt repositories and GPU wheel sources. The build verifies the SHA256 of each pinned wheel. See the [X2 AimDK site](https://x2-aimdk.agibot.com/) and [runtime package sources](../../runtime/README.md).

## 2. Build and enter the container

On the **PC2 host as `agi`**, open a terminal and change into the repository root (the directory that contains `container/`). Otherwise the relative script paths below will not resolve:

```bash
cd /home/agi/perception   # replace with the path where you placed this repository
pwd                       # confirm container/ exists in this directory
ls container/
```

After `pwd` matches and `container/` is present, run:

```bash
bash container/build_image.sh
bash container/run.sh
podman exec -it open-perception bash
```

`run.sh` removes any container with the same name (default `open-perception`) and recreates it, so files inside the container that are not on a mounted path are lost. When the container already exists and the mounts are unchanged, use `podman start open-perception` and `podman exec -it open-perception bash` instead; save in-container data before a rebuild.

The shell opens at the repository root. The container mounts the host ROS, CUDA, TensorRT, devices, and `/tmp` for the camera sockets. `run.sh` requires a readable `/home/agi/.aima/env/super_client.xml` on the host and configures DDS inside the container. The default container memory limit is 8 GiB. See [image build cache errors](faq.md#1-image-build-fails-at-the-cache-mount) if the build fails at the cache mount.

## 3. Dependencies and download sources

The build needs network access:

- **apt system packages**: listed in [container/Containerfile](../../container/Containerfile); if they time out, edit `/etc/apt/sources.list` in the base image.
- **GPU Python wheels**: downloaded and SHA256-verified by [runtime/install.sh](../../runtime/install.sh); pinned versions and URLs are in [runtime/requirements.txt](../../runtime/requirements.txt). The script already prefers the Aliyun PyPI mirror, uses the Ultralytics release URL for PyTorch/torchvision, and falls back to Jetson AI Lab.

**If the network times out, switch the download source yourself**; no other mirror is configured here. Change the
mirror prefix in `runtime/install.sh` or the wheel URLs in `runtime/requirements.txt`, then rebuild the image.

## 4. Build the workspace

Run the build **inside the container** and look for `Done.` before continuing. `JOBS` sets native build parallelism and defaults to 4.

```bash
bash container/build.sh
```

The build compiles the perception libraries and ROS messages and installs the nodes, parameters, launch files, and bundled engines. Prepare matching engines if the hardware or TensorRT version changes.

## 5. Calibrate and launch perception

Once the build finishes, enable the stereo camera and calibrate it from the same container. If you already have a calibration measured on this robot, use that file. The intrinsics must match the cropped 2048×1536 image. See [stereo camera calibration](../../tools/calibration/README.md).

For the first launch, pass the generated `results/stereo_calibration.json` with `calibration:=` and use an absolute path readable inside the container. Using a separate file requires no rebuild. To omit `calibration:=` on future launches, replace the bundled example with your measured calibration and build again. See the [bundled calibration file](../../src/open_perception_bringup/config/stereo_calibration.json).

Follow the usage examples to load the runtime environment, launch perception, and check the output. Full mapping needs localization to provide the world-to-body transform (`map → base_link` with closed-source localization, `camera_init → body_zup` with open-source localization) and the camera mounting TF. See [usage examples](usage-examples.md) and [interface reference](interfaces.md).

## 6. Re-enter or stop the container

Press **Ctrl+C** in the launch terminal to stop perception. To stop the container, run `podman stop open-perception` on the host. If the container is stopped after a reboot, start it on the host and enter it. For a running container, use only the second command.

```bash
podman start open-perception
podman exec -it open-perception bash
```

Follow the usage examples to launch perception after entering. When the mounts change, stop perception, save any data you need from the container, and run `bash container/run.sh` on the host.

After moving the workspace, clear its generated `build/`, `install/`, and `log/` directories from the new repository root and rebuild. After changing source or bundled configuration, rebuild and load the workspace environment again.
