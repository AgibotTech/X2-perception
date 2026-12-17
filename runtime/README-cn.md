# GPU Python 依赖

**简体中文** | [English](README.md)

容器构建时调用 `install.sh`，从公开软件源下载 `requirements.txt` 中的固定版本 wheel，并校验 SHA256。下载支持分段传输与断点续传，已校验的文件保存在容器构建缓存中。适用环境为 Jetson Orin、aarch64、Python 3.10、CUDA 12.6。

| 来源 | 依赖 |
|---|---|
| [Ultralytics Jetson 安装指南](https://docs.ultralytics.com/guides/nvidia-jetson/) | PyTorch 2.10.0、torchvision 0.25.0（备用来源为 [Jetson AI Lab](https://pypi.jetson-ai-lab.io/jp6/cu126/)） |
| [阿里云 PyPI 镜像](https://mirrors.aliyun.com/pypi/simple/)（缺失时访问原始源） | Ultralytics 8.4.121、lap、NumPy、nanobind、cuDSS、CUPTI 及 Python 依赖 |
| 系统 apt 软件源 | 图像处理、科学计算、ROS 环境配套依赖 |

Python wheel 安装到 `/opt/open_perception/site-packages`，保留包元数据与许可证。cuDSS 和 CUPTI 的动态库路径写入容器的 `ldconfig` 配置。CUDA、TensorRT 和 ROS 通过 `container/run.sh` 从宿主机挂载。

安装清单用于 TensorRT 推理与跟踪；模型导出和 PyTorch 编译器工具链不在安装范围内。安装时使用 `--no-deps`，避免 pip 替换基础环境中的 OpenCV、ROS 或选用其他 PyTorch wheel。更改硬件、Python 或 CUDA 版本时，应选择匹配的 GPU wheel 并更新校验值。

## 构建

在宿主机 agi 终端、模块根目录执行：

```bash
bash container/build.sh
```

构建需能访问上述公开软件源。下载失败时构建会停止，重新运行同一命令会复用已校验的文件，并续传未完成的下载。不支持 Range 的备用源使用单连接整文件下载。
