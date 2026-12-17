# GPU Python dependencies

**English** | [简体中文](README-cn.md)

The container build calls `install.sh` to download the pinned wheels listed in `requirements.txt` from public sources and verify each SHA256. Downloads support ranged and resumable transfers, and verified files stay in the container build cache. The target environment is Jetson Orin, aarch64, Python 3.10, CUDA 12.6.

| Source | Dependencies |
|---|---|
| [Ultralytics Jetson install guide](https://docs.ultralytics.com/guides/nvidia-jetson/) | PyTorch 2.10.0, torchvision 0.25.0 (fallback: [Jetson AI Lab](https://pypi.jetson-ai-lab.io/jp6/cu126/)) |
| [Alibaba Cloud PyPI mirror](https://mirrors.aliyun.com/pypi/simple/) (original source when missing) | Ultralytics 8.4.121, lap, NumPy, nanobind, cuDSS, CUPTI, and Python dependencies |
| System apt repositories | Image processing, scientific computing, and ROS companion dependencies |

Wheels install to `/opt/open_perception/site-packages` with package metadata and licenses preserved. The cuDSS and CUPTI library paths go into the container `ldconfig` configuration. CUDA, TensorRT, and ROS are mounted from the host by `container/run.sh`.

The install list covers TensorRT inference and tracking; model export and PyTorch compiler toolchains are out of scope. Installation uses `--no-deps` so pip does not replace the OpenCV or ROS in the base environment or select other PyTorch wheels. After changing hardware, Python, or CUDA versions, select matching GPU wheels and update the checksums.

## Build

Run the following in the host `agi` terminal at the module root:

```bash
bash container/build.sh
```

The build needs access to the public sources above. A failed download stops the build; rerunning the same command reuses verified files and resumes unfinished downloads. Fallback mirrors without Range support use a single-connection full-file download.
