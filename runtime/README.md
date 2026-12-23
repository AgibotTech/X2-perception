# GPU Python dependencies

**English** | [简体中文](README-cn.md)

The container build calls `runtime/install.sh` to download the pinned wheels listed in `runtime/requirements.txt` from public sources and verify each SHA256. Downloads support ranged and resumable transfers, and verified files stay in the container build cache. The target environment is Jetson Orin, aarch64, Python 3.10, CUDA 12.6.

| Source | Dependencies |
|---|---|
| [Ultralytics Jetson install guide](https://docs.ultralytics.com/guides/nvidia-jetson/) | PyTorch 2.10.0, torchvision 0.25.0 (fallback: [Jetson AI Lab](https://pypi.jetson-ai-lab.io/jp6/cu126/)) |
| [Alibaba Cloud PyPI mirror](https://mirrors.aliyun.com/pypi/simple/) (original source when missing) | Ultralytics 8.4.121, lap, NumPy, nanobind, cuDSS, CUPTI, and Python dependencies |
| System apt repositories | Image processing, scientific computing, and ROS companion dependencies |

Wheels install to `/opt/open_perception/site-packages` with package metadata and licenses preserved. The cuDSS and CUPTI library paths go into the container `ldconfig` configuration. CUDA, TensorRT, and ROS are mounted from the host by `container/run.sh`.

The install list covers TensorRT inference and tracking; model export and PyTorch compiler toolchains are out of scope. This document describes only the Python runtime dependencies and their public download sources; it does not document model provenance, model conversion, or redistribution authorization. See [models/README.md](../models/README.md) for the bundled YOLO files and [Licenses and authorization scope](../LICENSES.md) before redistributing any asset.

Installation uses `--no-deps` so pip does not replace the OpenCV or ROS in the base environment or select other PyTorch wheels. After changing hardware, Python, or CUDA versions, select matching GPU wheels and update the checksums.

## 1. Image build and failed downloads

These dependencies are installed when building the image on the host, not when building the workspace inside the container. See [Getting started](../docs/en/getting-started.md#2-build-and-enter-the-container) for the complete procedure. The build needs access to the public sources above. A failed download stops the build; rerunning the same image build command reuses verified files and resumes unfinished downloads. Fallback mirrors without Range support use a single-connection full-file download.
