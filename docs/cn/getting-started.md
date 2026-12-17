# 上手指南

[仓库首页](../../README-cn.md)

## 目录

1. [准备环境](#1-准备环境)
2. [创建并进入容器](#2-创建并进入容器)
3. [依赖与下载源](#3-依赖与下载源)
4. [构建工作区](#4-构建工作区)
5. [标定并启动感知](#5-标定并启动感知)
6. [重启与清理](#6-重启与清理)

> **安全提示：** 使用前请关闭与感知冲突的原生 `perception` 程序；感知输出不能作为避障的唯一依据。
> 完整要求见[仓库首页的安全声明](../../README-cn.md#3-安全声明)。

## 1. 准备环境

在 X2 PC2 宿主机用 `agi` 用户准备本仓库。机器人固件与 AimDK SDK 需与本模块同属 1.2 代，并提供相机 HAL、DDS 配置及 `aimdk_msgs`。

| 项目 | 要求 |
|---|---|
| 硬件与系统 | Jetson Orin NX，aarch64，Ubuntu 22.04 |
| GPU 运行环境 | CUDA 12.6、TensorRT 10.7 |
| ROS 与 Python | ROS 2 Humble、Python 3.10。宿主机 `/opt/ros/humble` 需提供 `grid_map_msgs` |
| 容器内 Python GPU 依赖 | PyTorch 2.10.0（CUDA 12.6）、torchvision 0.25.0、Ultralytics 8.4.121 |
| 启动感知时整机可用内存 | 至少 3.5 GiB |

按 X2 AimDK 官网的「在容器中开发」章节构建基础镜像 `localhost/agi/aimdk-dev:dev`。构建感知镜像需要访问系统 apt 软件源和 GPU wheel 下载源，并校验固定版本 wheel 的 SHA256。参见 [X2 AimDK 官网](https://x2-aimdk.agibot.com/)和[运行依赖来源](../../runtime/README.md)。

## 2. 创建并进入容器

在 **PC2 宿主机 `agi` 终端**执行。先进入本仓库根目录（即包含 `container/` 的目录），否则下面的相对路径会找不到脚本：

```bash
cd /home/agi/perception   # 换成你实际放置本仓库的路径
pwd                       # 确认当前目录下有 container/
ls container/
```

确认 `pwd` 输出与 `container/` 存在后，再执行：

```bash
bash container/build_image.sh
bash container/run.sh
podman exec -it open-perception bash
```

`run.sh` 会先删除同名容器（默认 `open-perception`）再重新创建，容器内不属于挂载目录的文件会丢失。已有容器且挂载未变时，改用 `podman start open-perception` 和 `podman exec -it open-perception bash`；确实需要重建时，先保存容器内的数据。

进入后工作目录就是仓库根目录。容器挂载宿主机 ROS、CUDA、TensorRT、设备以及包含相机 socket 的 `/tmp`。`run.sh` 要求宿主机可读 `/home/agi/.aima/env/super_client.xml`，并自动设置容器内的 DDS 配置。默认容器内存上限为 8 GiB。镜像构建遇到缓存挂载错误时，见[常见问题](faq.md#1-镜像构建报缓存挂载错误)。

## 3. 依赖与下载源

构建需要联网：

- **apt 系统包**：清单在 [container/Containerfile](../../container/Containerfile)，超时请改基础镜像的 `/etc/apt/sources.list`。
- **GPU Python wheel**：由 [runtime/install.sh](../../runtime/install.sh) 下载并校验 SHA256，固定版本与地址见 [runtime/requirements.txt](../../runtime/requirements.txt)。脚本已优先使用阿里云 PyPI 镜像，PyTorch/torchvision 走 Ultralytics 发布地址、备用 Jetson AI Lab。

**网络超时请自行更换下载源**，仓库不内置其他镜像站。替换 `runtime/install.sh` 中的镜像前缀，或在 `runtime/requirements.txt` 中改 wheel 地址后重新构建镜像。

## 4. 构建工作区

在**容器内**执行，看到 `Done.` 后进入下一步。`JOBS` 控制底层编译并行度，默认 4。

```bash
bash container/build.sh
```

脚本会编译感知库和 ROS 消息，并安装节点、参数、启动文件及随包引擎。更换硬件或 TensorRT 版本时应准备匹配的引擎。

## 5. 标定并启动感知

编译完成后，在同一个容器里启用双目相机并按标定指南操作。已有本机实测标定时，直接使用现有文件。标定内参须匹配裁剪后的 2048×1536 图像。参见[双目相机标定](../../tools/calibration/README-cn.md)。

首次启动时，将生成的 `results/stereo_calibration.json` 通过 `calibration:=` 传入，使用容器内可读的绝对路径。使用外部文件无需再编译。若希望以后省略 `calibration:=`，可用实测文件替换包内示例标定，再执行一次构建。参见[包内标定文件](../../src/open_perception_bringup/config/stereo_calibration.json)。

按使用示例加载运行环境、启动和验证输出。完整地图功能需要定位提供世界系到机体坐标系的变换（闭源定位为 `map → base_link`，开源定位为 `camera_init → body_zup`），以及相机到机身的安装 TF。参见[使用示例](usage-examples.md)和[输入接口](interfaces.md#2-输入接口)。

## 6. 重启与清理

在启动终端按 **Ctrl+C** 停止感知。若需关闭容器，在宿主机执行 `podman stop open-perception`。机器人重启后，若容器已停止，在宿主机启动再进入。正在运行的容器可直接执行第二条命令。

```bash
podman start open-perception
podman exec -it open-perception bash
```

容器启动后，按使用示例启动感知。挂载变化时，先停止感知并保存容器内需要保留的数据，再在宿主机执行 `bash container/run.sh`。

工作区移动后，在新工作区根目录清理生成的 `build/`、`install/`、`log/` 再重建。修改源码或包内配置后，重新构建并加载工作区环境。
