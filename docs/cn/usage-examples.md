# 使用示例

[仓库首页](../../README-cn.md)

## 目录

1. [加载运行环境](#1-加载运行环境)
2. [启动完整感知](#2-启动完整感知)
3. [只运行双目](#3-只运行双目)
4. [确认输出与可视化](#4-确认输出与可视化)
5. [启动参数](#5-启动参数)

## 1. 加载运行环境

### 1.1 前置条件

先完成以下三项，缺一项就无法得到可信输出：

1. **容器与工作区**：按[上手指南](getting-started.md)构建镜像、启动容器并执行 `bash container/build.sh`，看到 `Done.`。
2. **双目标定**：仓库包内自带的 `config/stereo_calibration.json` 只是格式示例，不是本机实测值。直接用它能跑起来，但深度尺度和障碍位置会偏。首次使用请按[双目相机标定](../../tools/calibration/README-cn.md)采集本机标定，生成 `results/stereo_calibration.json`，启动时通过 `calibration:=` 传入；也可用实测文件替换包内文件后重新构建，以后省略该参数。
3. **定位（仅完整感知需要）**：完整感知要求能查到世界系到机体坐标系的变换以及 `base_link → stereo_head_front` 相机链。闭源定位查 `map → base_link`；开源定位加 `fixed_frame:=body_zup`，查 `camera_init → body_zup`。如果所需输入在 60 秒内仍未就绪，`wait_for_inputs` 会判定失败并关闭整条链路。只运行双目（第 3 节）不需要定位。

### 1.2 加载环境

感知容器不会自动加载本仓库工作区，每个用于启动或执行 `ros2` 检查的容器终端都要手动加载一次，否则找不到 `open_perception_bringup`。进入本仓库根目录后执行以下命令（`pwd` 应显示包含 `container/` 的目录）。

```bash
cd /home/agi/perception   # 换成你实际放置本仓库的路径
pwd
source /opt/ros/humble/setup.bash
source install/setup.bash
```

刚执行完 `bash container/build.sh` 时必须重开终端或重新加载，构建脚本不会把环境留在当前 shell。

以下命令已与仓库脚本和启动参数核对。

## 2. 启动完整感知

先确认机器人定位已启动，且满足[前置条件](#11-前置条件)中的 TF 要求。将示例中的标定路径替换为容器内可读的本机实测文件路径。默认启动 FFS、GPU 阈值地图和 YOLO，彩色点云话题默认关闭。

```bash
CALIBRATION=/path/to/stereo_calibration.json
ros2 launch open_perception_bringup perception.launch.py calibration:="$CALIBRATION"
```

若已将实测标定安装为包内默认值，可省略 `calibration:=`。启动时双目先运行，校正图像、CameraInfo 和 TF 就绪后加载 YOLO。地图由独立进程发布。

### 2.1 开源定位（FAST-LIO）

使用开源 SLAM 时传入 `fixed_frame:=body_zup`；默认的 `base_link` 对应闭源定位。开源链路的完整 TF 是 `map → camera_init → body_zup`，感知用其中的 `camera_init → body_zup` 做帧间历史重投影。

```bash
ros2 launch open_perception_bringup perception.launch.py \
  fixed_frame:=body_zup \
  calibration:="$CALIBRATION"
```

切换为 LAS2-H 时先按 **Ctrl+C** 停止当前感知，再启动以下命令。同一时间只运行一套感知。切换模型无需重新构建，启动时只加载所选模型。

```bash
ros2 launch open_perception_bringup perception.launch.py stereo_model:=las calibration:="$CALIBRATION"
```

## 3. 只运行双目

只需要深度、校正图像和彩色点云时，关闭语义和地图即可跳过定位 TF 检查。启用双目相机，并沿用上面设置的 `CALIBRATION`。

```bash
ros2 launch open_perception_bringup perception.launch.py \
  calibration:="$CALIBRATION" \
  enable_semantics:=false enable_mapping:=false publish_points:=true
```

只调试双目节点时，也可运行 `ros2 run open_perception_bringup stereo_node --stereo-model ffs`。可将 `ffs` 改为 `las`。需要完整感知时使用上面的 launch 入口。

## 4. 确认输出与可视化

保持感知运行，在另一个已加载环境的容器终端逐条检查。`hz` 持续采样，查看结果后用 **Ctrl+C** 结束当前检查。

```bash
ros2 topic hz /open_perception/depth
ros2 topic hz /open_perception/grid_map
ros2 topic hz /open_perception/yolo_seg_image
ros2 topic echo /open_perception/diagnostics
```

双目模式应看到持续的深度输出。完整模式还应看到高程图和 YOLO 分割图像频率。诊断中的 `last_result.stereo_model` 显示正在使用的模型。输出缺失时见[运行排查](faq.md#3-启动后没有预期输出)。

在 RViz 或 Foxglove 中将固定坐标系设为 `fixed_frame`（闭源定位为 `base_link`，开源定位为 `body_zup`），按需添加以下显示项。地图和行人标记以 `fixed_frame` 发布；彩色点云使用 `open_perception_left_rect_optical_frame`，没有 `base_link` 到相机的 TF 时，点云显示改用这个光学帧。

| 查看内容 | 显示类型 | 话题 | 说明 |
|---|---|---|---|
| 二维占据栅格 | `OccupancyGrid`（RViz 中添加 Map） | `/open_perception/occupancy_grid` | 显示局部占据地图 |
| 行人轮廓 | `MarkerArray` | `/open_perception/person_markers` | 行人圈覆盖可见深度点的水平范围；未检测到行人、没有有效深度，或轮廓中心落在局部栅格范围外时不显示 |
| 高程图 | `GridMap` | `/open_perception/grid_map` | 显示机器人周围各栅格的高度 |
| 彩色点云（可选） | `PointCloud2` | `/open_perception/points` | 显示双目相机视野内的三维彩色点云 |

如需查看彩色点云，启动时设置 `publish_points:=true`。

查看完成后，在感知启动终端按 **Ctrl+C**，等待退出。

## 5. 启动参数

以 `参数名:=值` 传给 [`perception.launch.py`](../../src/open_perception_bringup/launch/perception.launch.py)。默认文件路径相对已安装的 `open_perception_bringup` 包共享目录。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `stereo_model` | `ffs` | `las` 或 `ffs`，重启后生效 |
| `calibration` | `config/stereo_calibration.json` | 本机实测双目标定文件。包内文件仅供格式参考 |
| `fixed_frame` | `base_link` | 地图和行人标记坐标系。闭源定位用 `base_link`；开源定位用 `body_zup`，世界系相应变为 `camera_init` |
| `params_file` | `config/perception.yaml` | YOLO 节点参数文件 |
| `yolo_model` | `models/yolo26n-seg.engine` | 语义分割 TensorRT 引擎 |
| `pair_tolerance_ms` | `1.0` | 左右图像采集时间戳的配对容差，单位毫秒 |
| `roi_x` / `roi_y` | `8` / `8` | 标定 ROI 起点，单位像素，须为非负偶数 |
| `publish_points` | `false` | 发布彩色点云 |
| `enable_semantics` | `true` | 启动 YOLO 和语义输出 |
| `enable_mapping` | `true` | 启动 GPU 几何地图与独立发布进程 |

[`perception.yaml`](../../src/open_perception_bringup/config/perception.yaml) 配置 YOLO 的输入和输出话题及跟踪器。默认启动入口关闭 YOLO 自身的几何地图，GPU 几何地图由双目节点配置。
