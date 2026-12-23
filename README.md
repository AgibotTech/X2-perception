# open_perception — Stereo Perception for AimDK

**English** | [简体中文](README-cn.md)

## 1. Overview

This project uses images from the AgiBot X2's left and right cameras to estimate distances and produce a depth image. The full pipeline also produces ground elevation maps, obstacle grids, and images that mark regions occupied by people for downstream modules. Perception itself does not drive the robot.

The project uses Fast-FoundationStereo or LiteAnyStereoV2 for depth and YOLO for image segmentation. It adds stereo processing, TensorRT inference, and ROS 2 map publishing for the X2's Jetson board.

**First run:** Follow [Getting started](docs/en/getting-started.md) to run stereo depth on an X2. You need both camera streams and calibration measured on that robot, but not localization.

[![Lingxi X2 stereo perception demo](docs/assets/demo-cover.png)](docs/assets/demo.mp4)

Click the cover to play the demo video (about 40 seconds, 1280×720): stereo perception running on the robot with its output shown.

## 2. Platform and versions

| Item | Requirement |
| --- | --- |
| Robot | AgiBot X2, PC2 (Jetson Orin NX, aarch64) |
| Version | Based on **AimDK 1.2**; firmware and SDK must match |
| System | Ubuntu 22.04, ROS 2 Humble, Python 3.10 |
| Acceleration | CUDA 12.6, TensorRT 10.7 |
| Container | Rootless Podman with camera HAL, DDS configuration, and `aimdk_msgs` |
| Account | `agi` |

At least 3.5 GiB of free memory is required to start perception.

Localization frames: `fixed_frame` selects the body frame for perception. Closed-source localization uses the default
`base_link`, with `map` as the world frame. Open-source localization (FAST-LIO) uses `fixed_frame:=body_zup`, with
`camera_init` as the world frame. Maps and person markers carry `fixed_frame` as their `frame_id`.

## 3. Safety notice

**This module is a reference implementation provided as is. It makes no guarantee about perception accuracy,
person detection, or obstacle detection.** Users must perform their own site assessment, calibration, and acceptance
testing, and bear all consequences of using this module.

Confirm the following before use:

1. **Disable the native perception.** Native navigation is a group of programs (`slam`, `map_manager`, `pnc`,
   `perception`), each started and stopped independently. Stop only the `perception` program that conflicts with
   this module and leave the rest running. This module works with other open-source or closed-source localization
   and PnC stacks.
2. **Output does not replace safety mechanisms.** Depth, elevation maps, occupancy grids, and person markers can miss
   or falsely detect objects. They must not be the sole basis for obstacle avoidance or collision decisions, and do
   not replace the robot's native safety protection.
3. **Motion risk.** Perception does not drive joints, but downstream PnC uses these outputs to move the robot. During
   integration, keep the robot stationary or have the on-site operator confirm that the area is clear, that no
   teleoperation is conflicting, and that the hardware emergency stop is reachable.
4. **Emergency stop first.** Always use the hardware emergency stop in an emergency. This module provides no software
   substitute for it.

## 4. Get the SDK

Download the SDK and version information from the AgiBot X2 site:

<https://x2-aimdk.agibot.com/>

Follow the site's "develop in a container" section to build the base image `localhost/agi/aimdk-dev:dev`. The host `/opt/ros/humble` must provide `grid_map_msgs`.

## 5. Upstream projects and modifications

This module combines several open-source models and algorithms. Changes focus on the TensorRT inference wrapper, the
Jetson stereo pipeline, and the ROS 2 map publishers. The full list and licenses are in
[Third-party notices](THIRD_PARTY_NOTICES.md).

| Upstream | License | Location in this module | Main modifications |
| --- | --- | --- | --- |
| [Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) (NVIDIA) | NVIDIA license; Section 3.3 restricts use to non-commercial research | `native/`, `engines/feature_runner_fp16.engine`, `engines/post_runner_fp16.engine` | Original TensorRT inference wrapper and GWC volume backend replacing the PyTorch path; two exported engines with pinned weight fingerprints |
| [LiteAnyStereo](https://github.com/TomTomTommi/LiteAnyStereo) (LAS2-H) | MIT | `engines/las2_h_fp16.engine`, `python/las_predictor.py` | TensorRT engine and predictor wrapper as a lighter alternative to FFS |
| [Patchwork++](https://github.com/url-kaist/patchwork-plusplus) | BSD-2-Clause | `ground/cpp/` | Ground-segmentation core plus new CUDA ground/elevation map generation (`ground/*.cu`, `ground/ground_c_api.cpp`) |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | `models/`, `src/open_perception_bringup/open_perception/yolo_seg_node.py` | Exported YOLO26n-seg ONNX and TensorRT engine, wired to ROS 2 topics, ByteTrack, and person markers |
| [PyTorch](https://github.com/pytorch/pytorch), torchvision | BSD-3-Clause | `runtime/requirements.txt` | Uses the Ultralytics Jetson aarch64 wheels with pinned versions and SHA256 |

Model weight provenance, engine fingerprints, and redistribution terms are in
[engines/engine_report.json](engines/engine_report.json), [engines/las2h_manifest.json](engines/las2h_manifest.json),
and [models/README.md](models/README.md).

## 6. Documentation

For a first deployment, start with Getting started and complete the environment setup, fixed-path image build, container start, and workspace build:

- [Getting started](docs/en/getting-started.md) — Environment, fixed image path, dependency sources, calibration, launch, verification, and stop steps
- [Usage examples](docs/en/usage-examples.md) — Full perception, stereo model switching, color point clouds, and launch arguments
- [Interfaces](docs/en/interfaces.md) — Sensors, inputs, and outputs
- [Architecture](docs/en/architecture.md) — Module boundaries and data flow
- [FAQ](docs/en/faq.md) — Build, calibration, and runtime troubleshooting
- [Stereo camera calibration](tools/calibration/README.md) — Capture and fit thresholds, result format
- [Runtime dependencies](runtime/README.md) · [YOLO model files](models/README.md)

## 7. Licenses and authorization status

The root [LICENSE](LICENSE) applies Mulan PSL v2 only to the original code and documentation as currently declared; external authorization for the original portions remains to be confirmed.
Third-party components, models, and engines retain their own terms. The repository records open authorization and
redistribution questions; it does not claim that bundled weights or converted engines are authorized for every use.
See [Third-party notices](THIRD_PARTY_NOTICES.md) and [Licenses and authorization scope](LICENSES.md) before
redistributing source, models, engines, or images.
