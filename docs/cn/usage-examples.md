# 使用示例

[仓库首页](../../README-cn.md) · [双目深度上手指南](getting-started.md)

## 目录

1. [启动完整感知](#1-启动完整感知)
2. [切换双目模型](#2-切换双目模型)
3. [运行双目与彩色点云](#3-运行双目与彩色点云)
4. [查看地图与行人标记](#4-查看地图与行人标记)
5. [启动参数](#5-启动参数)

## 1. 启动完整感知

1. 先按[上手指南](getting-started.md)验证双目深度并停止首跑。沿用工作区、两路相机流、实测标定和 `CALIBRATION`；新开终端时重新加载环境并设置该变量为实测 JSON 的容器内绝对路径。完整感知还需要匹配的 YOLO 引擎和机器人发布的 TF（ROS 2 坐标变换）。按对应定位系统的说明准备定位，不要为验证感知而让机器人移动。

   | 启动参数 | 填什么 |
   |---|---|
   | `fixed_frame` | 原生闭源定位默认 `base_link`，需要 `map → base_link`；开源 FAST-LIO 使用 `body_zup`，需要 `camera_init → body_zup` 并能从 `body_zup` 变换到 `base_link` |
   | `enable_mapping` | 保持默认 `true`，开启几何地图 |
   | `enable_semantics` | 保持默认 `true`，开启 YOLO |
   | `yolo_model` | 默认加载随包引擎；有兼容且可使用的替代引擎时，传入容器内绝对路径，见 [YOLO 模型文件](../../models/README-cn.md) |

2. 确认 `base_link → stereo_head_front` 相机安装链可用。[输入接口](interfaces.md#2-输入接口)说明其用途。**执行位置：已加载环境的 `open-perception` 容器 · 仓库根目录。** 以下以闭源定位为例；FAST-LIO 在命令末尾加 `fixed_frame:=body_zup`。如果标定使用了非默认裁剪起点，沿用首跑的 `roi_x` / `roi_y`。

   ```bash
   test -r "$CALIBRATION" && ros2 launch open_perception_bringup perception.launch.py \
     calibration:="$CALIBRATION"
   ```

3. 双目先启动；就绪节点检查校正图像、同坐标系的 CameraInfo 和 TF，默认 60 秒未就绪则退出整个启动。通过后才启动 YOLO；GPU 几何地图由双目链路计算，独立进程发布。在第二个已加载环境的容器终端、仓库根目录，逐条检查下列话题（每条用 **Ctrl+C** 退出）。正常时应持续收到地图和分割图像。没有输出见[运行排查](faq.md#3-启动后没有预期输出)。

   ```bash
   ros2 topic hz /open_perception/grid_map
   ```

   ```bash
   ros2 topic hz /open_perception/yolo_seg_image
   ```

4. 在启动终端按 **Ctrl+C** 并等待退出，再用上手指南的命令切回纯双目。

## 2. 切换双目模型

1. 按 **Ctrl+C** 停止当前启动并等待退出。默认 FFS 使用 `engines/feature_runner_fp16.engine` 和 `engines/post_runner_fp16.engine`；LAS2-H 使用 `engines/las2_h_fp16.engine`。使用与目标 Jetson/TensorRT 环境兼容、且适用授权已核实的引擎。引擎存在或能加载并不代表可再分发，见[许可证与授权范围](../../LICENSES-cn.md)。
2. 在首跑或完整感知命令末尾加 `stereo_model:=las`，保持其它参数不变。无需重新构建。**执行位置：已加载环境的容器 · 仓库根目录（检查终端）。** 待首帧处理后检查 `last_result.stereo_model` 为 `las`，按 **Ctrl+C** 结束检查：

   ```bash
   ros2 topic echo /open_perception/diagnostics
   ```

3. 停止启动后去掉 `stereo_model:=las` 恢复 FFS。

## 3. 运行双目与彩色点云

1. 停止当前启动。在[首跑命令](getting-started.md#5-启动并验证双目深度)末尾加 `publish_points:=true`，保持地图和语义关闭；不需要定位。
2. **执行位置：已加载环境的容器 · 仓库根目录（检查终端）。** 确认点云持续输出：

   ```bash
   ros2 topic hz /open_perception/points
   ```

3. 在 RViz 或 Foxglove 中添加 `PointCloud2` 显示，固定坐标系设为 `open_perception_left_rect_optical_frame`。检查后用 **Ctrl+C** 停止检查和启动，去掉 `publish_points:=true` 可切回首跑模式。

## 4. 查看地图与行人标记

完整感知运行后，可在 RViz 或 Foxglove 将固定坐标系设为 `fixed_frame`（`base_link` 或 `body_zup`）。为 `/open_perception/occupancy_grid` 添加 `OccupancyGrid` 显示，为 `/open_perception/person_markers` 添加 `MarkerArray` 显示。高程图 `/open_perception/grid_map` 需要支持 `grid_map_msgs/msg/GridMap` 的插件或面板。行人轮廓需要有效的检测与深度，且轮廓中心须落在局部栅格范围内。更多话题见[输出接口](interfaces.md#3-输出接口)。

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
