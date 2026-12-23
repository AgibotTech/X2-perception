# 接口参考

[仓库首页](../../README-cn.md)

## 目录

1. [使用的传感器](#1-使用的传感器)
2. [输入接口](#2-输入接口)
3. [输出接口](#3-输出接口)
4. [GPU 链路与性能](#4-gpu-链路与性能)

## 1. 使用的传感器

| 传感器 | 数据来源 | 格式与条件 |
|---|---|---|
| X2 头部前向双目相机（左目、右目） | 相机 HAL，通过 Unix socket 直连 | 双平面 pitch-linear NV12 DMA-BUF，所有模式均需要左右目，配对容差默认 1 ms |

左右目 socket 为 `/tmp/aimrt_dmabuf_aima_hal_sensor_stereo_head_front_{left,right}_rgb_image.sock`，分别将 `{left,right}` 替换为 `left` 和 `right`。[双目节点](../../live/stereo_node.py)

2064×1552 缓冲区默认从 `(8, 8)` 裁出 2048×1536 ROI。2048×1536 输入使用整幅图像。实测 OpenCV fisheye 标定 JSON 包含左右 K/D 和双目 R/T，需与裁剪后的图像匹配。[双目相机标定](../../tools/calibration/README-cn.md)

## 2. 输入接口

| 接口 | 来源 | 用途与条件 |
|---|---|---|
| `/tf`、`/tf_static` | ROS TF | 完整感知依赖定位的世界系和相机安装链。闭源定位查 `map → base_link`，开源定位查 `camera_init → body_zup`；两者都需要 `base_link → stereo_head_front` 相机链。纯双目模式不需要定位或相机安装 TF |
| `/open_perception/image`、`/open_perception/camera_info` | 模块内部双目节点 | 启动检查使用校正图像和内参，YOLO 也订阅这两个话题 |
| `/open_perception/depth` | 模块内部双目节点 | YOLO 订阅深度用于语义投影 |

[输入就绪检查](../../src/open_perception_bringup/scripts/wait_for_inputs) · [YOLO 节点](../../src/open_perception_bringup/open_perception/yolo_seg_node.py)

## 3. 输出接口

| 话题 | 消息类型 | 内容与启用条件 |
|---|---|---|
| `/open_perception/depth` | `sensor_msgs/msg/Image` | 640×288，`32FC1`，米，无效位置为 NaN |
| `/open_perception/image` | `sensor_msgs/msg/Image` | 与深度对齐的校正 BGR 图像 |
| `/open_perception/camera_info` | `sensor_msgs/msg/CameraInfo` | 校正和裁剪后的内参，Reliable、Transient Local |
| `/open_perception/grid_map` | `grid_map_msgs/msg/GridMap` | 地图模式的 `elevation`、`semantic`、`freespace`、`dynamic` 层。`semantic` 层由几何阈值生成（2 障碍、1 自由、NaN 未知），不是 YOLO 分类结果；`dynamic` 层为占位。默认几何地图不区分动静障碍 |
| `/open_perception/occupancy_grid` | `nav_msgs/msg/OccupancyGrid` | 地图模式的二维栅格，未知 -1、自由 0、障碍 100 |
| `/open_perception/yolo_seg_image` | `sensor_msgs/msg/Image` | 语义模式的 YOLO 分割可视化图像 |
| `/open_perception/person_markers` | `visualization_msgs/msg/MarkerArray` | 语义模式下有深度支持的行人轮廓圈和跟踪标签。轮廓中心落在局部栅格范围外时不发布 |
| `/open_perception/points` | `sensor_msgs/msg/PointCloud2` | `publish_points:=true` 时发布彩色点云 |
| `/open_perception/diagnostics` | `std_msgs/msg/String` | 双目处理状态和阶段耗时 |
| `/open_perception/grid_diagnostics` | `std_msgs/msg/String` | 地图处理、队列和发布诊断 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 感知相机坐标系的静态变换 |

图像、深度和点云使用 `open_perception_left_rect_optical_frame`。地图和行人标记使用 `fixed_frame`（闭源定位为 `base_link`，开源定位为 `body_zup`）。订阅传感器和地图话题时可选 Best Effort。地图进程只为已有订阅者构造对应地图消息。源码见[地图发布](../../live/threshold_map_ipc.py)和 [YOLO 节点](../../src/open_perception_bringup/open_perception/yolo_seg_node.py)。

启动参数见[使用示例](usage-examples.md#5-启动参数)。

## 4. GPU 链路与性能

相机图像先复制到独立 CPU 缓冲区，再进入 GPU 校正、裁剪、双目推理、深度和稀疏点云生成。阈值地图在 GPU 上由深度计算。YOLO 并行处理语义，TF 接收和 ROS 地图发布各有独立进程。CPU 管理共享数据，地图共享槽只保留最新结果。

| 模型 | 分辨率 / 最大视差 | 迭代次数与 FP16 引擎 | 清单与 SHA256 |
|---|---|---|---|
| LAS2-H | 640×288 / 192 px | 4 次，单 TensorRT 引擎 | [las2h_manifest.json](../../engines/las2h_manifest.json) |
| FFS | 640×288 / 192 px | 8 次，feature → CUDA GWC → post | [engine_report.json](../../engines/engine_report.json) |

两种模型共用标定、视野裁剪、视差像素单位、CUDA 过滤、地图、TF 和输出话题。深度边缘孤立点过滤在步长为 4 的采样网格上检查 5×5 邻域。三维半径为 `0.04 + 0.025 × 深度` 米，半径内其他采样点少于 3 个时删除该点。细线端点和很小的目标也可能被滤除。

地图固定为 8×8 m、分辨率 0.1 m，位于机体坐标系 `fixed_frame`，历史保留 0.5 秒。GPU 从低处点采样，用 RANSAC 和内点最小二乘拟合地面，最大倾角 25°，内点距离阈值 3.5 cm。内点不足时回退到水平地面估计。点沿地面法线高出 0.10～1.6 m 时计入障碍。单一平面在台阶和多坡面上可能误判。实现见 [GPU 流水线](../../live/gpu_pipeline.py)和 [CUDA 阈值地图](../../native/src/stereo/threshold_map.cu)。

GPU 阈值地图在全局地面拟合后，按 10×10 栅格（默认约 1 m）拟合局部平面。局部区域至少需要 32 个点，95% 的点须落在平面 2 cm 范围内，坡度不超过 25°。与全局地面一致的区域作为种子，相邻分区仅在公共边界两端高度差均不超过 3 cm 时接入。混合障碍或稀疏区域可使用直接相邻的已确认地面参考面，否则回退到全局平面。障碍高度相对于该区域参考面计算；不能将孤立平台直接作为地面。该坡度限制是感知拟合限制，不代表机器人运动能力。

下表保留原有 Jetson Orin NX 性能参考。测试启用 YOLO 并接入定位 TF，延迟从图像采集算到订阅端收到占据栅格。实际频率和延迟随系统负载变化。

| 模型 | 地图频率 | 采集到栅格接收延迟，中位数 / P95 |
|---|---|---|
| LAS2-H | 12.94 Hz | 154.9 / 186.7 ms |
| FFS | 5.40 Hz | 259.2 / 303.0 ms |
