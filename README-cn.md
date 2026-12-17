# open_perception —— AgiBot X2 双目感知模块

**简体中文** | [English](README.md)

## 1. 功能说明

为灵犀 X2 提供双目感知能力：

- **深度感知**：基于 Fast-FoundationStereo（FFS）或 LiteAnyStereoV2 LAS2-H 生成双目深度。
- **局部地图**：输出局部高程地图与占据栅格，供导航使用。
- **语义输出**：YOLO 输出语义分割图像和行人轮廓标记。

启动与标定方式见[使用示例](docs/cn/usage-examples.md)。

[![灵犀 X2 双目感知演示](docs/assets/demo-cover.png)](docs/assets/demo.mp4)

点击封面播放演示视频（约 40 秒，1280×720）：在实机上运行双目感知并查看输出。

## 2. 运行平台与版本

| 项目 | 要求 |
| --- | --- |
| 机器人 | 灵犀 X2，PC2（Jetson Orin NX，aarch64） |
| 版本 | 基于 **AimDK 1.2**，固件与 SDK 须同代 |
| 系统 | Ubuntu 22.04、ROS 2 Humble、Python 3.10 |
| 加速 | CUDA 12.6、TensorRT 10.7 |
| 容器 | rootless Podman，需相机 HAL、DDS 配置与 `aimdk_msgs` |
| 账号 | `agi` |

启动感知时整机至少需要 3.5 GiB 可用内存。

定位与坐标系：`fixed_frame` 选择感知的机体坐标系。闭源定位使用默认 `base_link`，世界系为 `map`；
开源定位（FAST-LIO）使用 `fixed_frame:=body_zup`，世界系为 `camera_init`。地图与行人标记的
`frame_id` 跟随 `fixed_frame`。

## 3. 安全声明

**本模块是参考实现，按现状提供，不构成对感知精度、行人识别或障碍检测的任何保证。**
使用者需自行完成场地评估、标定和运行验收，并自行承担使用本模块产生的一切后果。

使用前必须确认以下事项：

1. **关闭原生感知。** 原生导航由 `slam`、`map_manager`、`pnc`、`perception` 等多个程序组成，
   各自独立启停，只关闭其中与本模块冲突的 `perception` 即可，其余保持运行。
   本模块可与其他开源或闭源定位、PnC 搭配使用。
2. **输出不替代安全机制。** 深度、高程图、占据栅格和行人标记都可能漏检或误检，
   不能作为避障或碰撞判断的唯一依据，也不替代机器人原生的安全保护。
3. **运动风险。** 感知本身不驱动关节，但下游 PnC 会依据这些输出控制机器人运动。
   联调时须保持机器人静止或由现场人员确认场地清空、无遥操冲突、硬件急停可用并全程可触达。
4. **急停优先。** 紧急情况一律优先使用硬件急停，本模块不提供软件急停替代方案。

## 4. 获取 SDK

SDK 与版本信息从灵犀 X2 官网获取：

<https://x2-aimdk.agibot.com/>

按官网「在容器中开发」章节构建基础镜像 `localhost/agi/aimdk-dev:dev`。宿主机 `/opt/ros/humble` 需提供 `grid_map_msgs`。

## 5. 上游项目与改编说明

本模块组合了多个开源模型与算法，改动集中在 TensorRT 推理封装、Jetson 双目光流管线和 ROS 2 地图发布。
完整清单与许可见[第三方组件声明](THIRD_PARTY_NOTICES-cn.md)。

| 上游项目 | 许可 | 在本模块中的位置 | 主要改编 |
| --- | --- | --- | --- |
| [Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo)（NVIDIA） | NVIDIA 许可证，第 3.3 条限非商业研究用途 | `native/`、`engines/feature_runner_fp16.engine`、`engines/post_runner_fp16.engine` | 自研 TensorRT 推理封装与 GWC 体素后端，替换原 PyTorch 推理；导出双引擎并固定权重指纹 |
| [LiteAnyStereo](https://github.com/TomTomTommi/LiteAnyStereo)（LAS2-H） | MIT | `engines/las2_h_fp16.engine`、`python/las_predictor.py` | 增加 TensorRT 引擎与预测封装，作为 FFS 的轻量替代后端 |
| [Patchwork++](https://github.com/url-kaist/patchwork-plusplus) | BSD-2-Clause | `ground/cpp/` | 引入地面分割核心，并新增 CUDA 地面/高程图生成（`ground/*.cu`、`ground/ground_c_api.cpp`） |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | `models/`、`src/open_perception_bringup/open_perception/yolo_seg_node.py` | 导出 YOLO26n-seg 的 ONNX 与 TensorRT 引擎，接入 ROS 2 话题、ByteTrack 与行人标记 |
| [PyTorch](https://github.com/pytorch/pytorch)、torchvision | BSD-3-Clause | `runtime/requirements.txt` | 使用 Ultralytics 发布的 Jetson aarch64 wheel，固定版本与 SHA256 |

模型权重来源、引擎指纹和再分发条件见 [engines/engine_report.json](engines/engine_report.json)、
[engines/las2h_manifest.json](engines/las2h_manifest.json) 与 [models/README-cn.md](models/README-cn.md)。

## 6. 文档

首次部署从上手指南开始，依次完成环境准备、镜像构建、容器启动和编译：

- [上手指南](docs/cn/getting-started.md) — 环境准备、容器构建、依赖下载源、编译验证
- [使用示例](docs/cn/usage-examples.md) — 完整感知、只运行双目、输出检查、启动参数
- [接口参考](docs/cn/interfaces.md) — 传感器、输入与输出接口
- [架构说明](docs/cn/architecture.md) — 模块边界与数据流
- [常见问题](docs/cn/faq.md) — 构建、标定与运行排查

## 7. 许可证

本仓库原创代码与文档采用[木兰宽松许可证第 2 版](LICENSE)。
第三方组件适用各自的许可证，其中 FFS 原生代码受 NVIDIA 许可证非商业研究限制，Ultralytics 运行包为 GNU AGPL v3。
组件范围见[第三方组件说明](THIRD_PARTY_NOTICES-cn.md)，授权范围见[许可证与授权范围](LICENSES-cn.md)。
