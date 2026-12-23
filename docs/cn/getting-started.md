# 上手指南

[仓库首页](../../README-cn.md)

首次在 X2 实机上运行时，先确认有持续的双目深度输出。这条路线只需要左右相机流、本机实测标定和匹配的双目引擎，不依赖定位或相机安装 TF，也不启动地图或 YOLO 节点。没有实机时，本指南不提供离线替代示例。

## 目录

1. [准备环境](#1-准备环境)
2. [创建并进入容器](#2-创建并进入容器)
3. [构建工作区](#3-构建工作区)
4. [检查相机并准备标定](#4-检查相机并准备标定)
5. [启动并验证双目深度](#5-启动并验证双目深度)
6. [停止与恢复](#6-停止与恢复)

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
| 启动感知时整机可用内存（在宿主机用 `free -h` 检查 `available`） | 至少 3.5 GiB |

按 X2 AimDK 官网的「在容器中开发」章节构建基础镜像 `localhost/agi/aimdk-dev:dev`。构建感知镜像需要访问系统 apt 软件源和 GPU wheel 下载源。构建脚本不会自动拉取基础镜像；GPU wheel 使用固定版本并校验 SHA256。参见 [X2 AimDK 官网](https://x2-aimdk.agibot.com/)和[运行依赖来源](../../runtime/README-cn.md)。

## 2. 创建并进入容器

在 **PC2 宿主机 `agi` 终端**执行。先进入本仓库根目录（即包含 `container/` 的目录），否则下面的相对路径会找不到脚本。把示例中的 `/path/to/perception` 换成你实际放置本仓库的路径：

```bash
cd /path/to/perception
pwd
ls container/
```

确认 `pwd` 输出与 `container/` 存在后，构建并运行固定镜像路径 `localhost/agi/open-perception:640x288`：

```bash
bash container/build_image.sh
bash container/run.sh
podman exec -it open-perception bash
```

`container/build_image.sh` 和 `container/run.sh` 默认使用同一镜像路径。如果确实要使用其他标签，给两条命令都传入相同的 `IMAGE` 值，不要混用镜像标签。`run.sh` 会先删除同名容器（默认 `open-perception`）再重新创建，容器内不属于挂载目录的文件会丢失。已有容器且挂载未变时，改用 `podman start open-perception` 和 `podman exec -it open-perception bash`；确实需要重建时，先保存容器内的数据。

镜像自身的默认工作目录是 `/home/agi`，但 `run.sh` 将仓库按宿主机的同一绝对路径挂载到容器并设为工作目录；不要求把仓库放到 `/home/agi/perception`。容器挂载宿主机 ROS、CUDA、TensorRT、设备以及包含相机 socket 的 `/tmp`。`run.sh` 要求宿主机可读 `/home/agi/.aima/env/super_client.xml`，并将其挂载到容器的 `/robot/software/entry/cfg/super_client.xml`，设为 DDS（ROS 2 通信）配置。默认容器内存上限为 8 GiB。镜像构建遇到缓存挂载错误时，见[常见问题](faq.md#1-镜像构建报缓存挂载错误)。

## 3. 构建工作区

在**容器内**执行，看到 `Done.` 后进入下一步。`JOBS` 控制底层编译并行度，默认 4。

```bash
bash container/build.sh
```

脚本会编译感知库和 ROS 消息，并安装节点、参数、启动文件及随包引擎。更换硬件或 TensorRT 版本时应准备匹配的引擎。

## 4. 检查相机并准备标定

1. 按对应固件的设备说明开启头部前向左右相机。保持机器人静止，确认冲突的原生 `perception` 和本项目的感知节点均未运行。仓库不提供开启相机或启停原生服务的命令。
2. **执行位置：`open-perception` 容器内 · 仓库根目录。** 检查两路相机的本地连接端点（Unix socket）；采集工具中的 `RAW pairs=` 持续增加才表示配对确实在工作。

   ```bash
   test -S /tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_left_rgb_image.sock &&
     test -S /tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_right_rgb_image.sock
   ```

3. 已有同一机器人、相机和裁剪区域的实测 JSON 时，可跳过采集，将可读文件的容器内绝对路径赋给 `CALIBRATION`。不要使用[包内格式示例](../../src/open_perception_bringup/config/stereo_calibration.json)代替实测值。否则，准备平整的矩形棋盘格，实测单格边长（不含白边）；采集目标磁盘需至少有 3 GiB 空间。

   | 采集参数 | 填什么 |
   |---|---|
   | `--corners` | 内角点列数、行数；各至少 3 且不能相同，例如 6×5 方格填 `5 4` |
   | `--board-mm` | 实测单格边长，20–100 mm；把示例 `45` 换成实测值 |
   | `--seconds` | 采集时长，30–600 秒；首次可用 `120` |
   | `--output` | 尚不存在的输出目录；下例自动生成 |
   | `--roi` | 图像裁剪区域。2064×1552 缓冲区用默认 `8 8 2048 1536`；若原始缓冲区已是 2048×1536，采集时用 `0 0 2048 1536` |

4. **执行位置：同一容器 · 仓库根目录。** 下例不打开预览。将棋盘依次放在两只相机视野内的中心和边缘，改变距离和倾角，每个姿态短暂停稳，确保两目都能完整看到棋盘。让采集自行结束；不要提前按 Ctrl+C。

   ```bash
   CAPTURE="$PWD/tools/calibration/capture_$(date +%Y%m%d_%H%M%S)"
   bash tools/calibration/run.sh --corners 5 4 --board-mm 45 --seconds 120 \
     --no-preview --output "$CAPTURE"
   CALIBRATION="$CAPTURE/results/stereo_calibration.json"
   ```

5. 确认工具打印 `Joint intrinsics + stereo result:` 且生成 `results/stereo_calibration.json`；检查同目录 `report.json` 的拟合基线、重投影与极线误差。无预览时可检查采集目录内保存的左右 PNG；若棋盘不完整或拟合失败，用新目录重采。采集与拟合的准确门槛见[双目相机标定](../../tools/calibration/README-cn.md#2-采集并标定)。通过工具检查不等于深度精度已经验收。

## 5. 启动并验证双目深度

1. 在每个启动或检查用的容器终端加载 ROS 2 和工作区。核对以下启动参数；外部标定文件不需要重新编译。

   | 启动参数 | 填什么 |
   |---|---|
   | `calibration` | 本机实测 JSON 的容器内绝对路径 |
   | `roi_x` | 与 2064×1552 原始缓冲区的标定裁剪横向起点一致，默认 `8`；原始图已是 2048×1536 时运行时自动取整幅 |
   | `roi_y` | 与 2064×1552 原始缓冲区的标定裁剪纵向起点一致，默认 `8`；原始图已是 2048×1536 时运行时自动取整幅 |
   | `enable_semantics` | `false`，不启动 YOLO |
   | `enable_mapping` | `false`，不启动地图；同时禁用语义后跳过定位就绪检查 |

2. **执行位置：同一容器 · 仓库根目录。** 沿用上一步的 `CALIBRATION`；使用已有标定或新开终端时，先将它设为实际路径。首次用默认 FFS，需两个匹配的引擎文件；若改用 LAS2-H，见[切换双目模型](usage-examples.md#2-切换双目模型)。

   ```bash
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   test -r "$CALIBRATION" && ros2 launch open_perception_bringup perception.launch.py \
     calibration:="$CALIBRATION" enable_semantics:=false enable_mapping:=false
   ```

3. 保持启动终端运行。**执行位置：PC2 宿主机 · 任意目录。** 打开第二个终端进入容器：

   ```bash
   podman exec -it open-perception bash
   ```

4. **执行位置：第二个容器终端 · 仓库根目录。** 正常时命令持续报告非零的 `average rate`。这只证实话题有数据；使用已知距离的静止物体验证深度尺度，并检查左右图像校正结果。没有数据时见[运行排查](faq.md#3-启动后没有预期输出)。

   ```bash
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 topic hz /open_perception/depth
   ```

## 6. 停止与恢复

1. 在检查终端按 **Ctrl+C** 结束采样；在启动终端按 **Ctrl+C** 并等待感知退出。由现场人员将此次调整过的相机和原生服务恢复到原先状态；不要同时运行原生和本项目的感知。
2. 若容器也是为本次操作启动且不再使用，**在 PC2 宿主机 · 任意目录**执行：

   ```bash
   podman stop open-perception
   ```

3. 下次使用，若容器已停止且挂载不变，在同一位置先执行 `podman start open-perception`，再按第 5 节进入容器、加载工作区并启动。若仓库搬家，先保留实测标定并清理新仓库目录中旧的 `build/`、`install/`、`log/`，重建容器和工作区。若需要地图或语义输出，再进入[完整感知示例](usage-examples.md#1-启动完整感知)。
