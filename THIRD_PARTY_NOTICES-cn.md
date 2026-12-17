# 第三方组件与许可证

**简体中文** | [English](THIRD_PARTY_NOTICES.md)

本模块包含多种授权的源码、模型和运行库；本文件不为整个模块授予统一许可证，也不替代各组件的完整许可证。
各组件的授权范围与公开前待办见 [LICENSES-cn.md](LICENSES-cn.md)。

| 组件 | 随包位置 | 许可证记录 | 上游地址 |
|---|---|---|---|
| Fast-FoundationStereo 原生推理代码 | `native/` | [NVIDIA 许可证](native/LICENSE.txt)，其中第 3.3 条限制为非商业研究用途 | <https://github.com/NVlabs/Fast-FoundationStereo> |
| FFS 双引擎 | `engines/feature_runner_fp16.engine`、`engines/post_runner_fp16.engine` | 由 FFS 权重导出，配置与权重指纹见 [engine_report.json](engines/engine_report.json)；转换格式不代表获得额外使用授权 | <https://github.com/NVlabs/Fast-FoundationStereo> |
| LiteAnyStereoV2 LAS2-H 模型与权重 | `engines/las2_h_fp16.engine`、`engines/las2h_manifest.json` | [MIT](licenses/LiteAnyStereoV2-LICENSE)，Copyright (c) 2025 Junpeng Jing。上游 commit `8c97bd4c4da3712c2ac60003a23201dfdb5935f4`；权重 `LAS2_H.pth` 来自 Hugging Face（同样标注 MIT），SHA256 与 `las2h_manifest.json` 的 `weight_sha256` 一致 | <https://github.com/TomTomTommi/LiteAnyStereo>、<https://huggingface.co/tomtomtommi/LiteAnyStereoV2> |
| Patchwork++ 地面分割 | `ground/cpp/` | [BSD 2-Clause](ground/LICENSE)，保留 KAIST Urban Robotics Lab 版权声明 | <https://github.com/url-kaist/patchwork-plusplus> |
| Ultralytics YOLO | `models/` 与容器中安装的 `ultralytics` | 运行包附带 [GNU AGPL v3](models/LICENSE)；另行取得的授权以对应授权文件为准 | <https://github.com/ultralytics/ultralytics> |
| PyTorch、torchvision、lap 及 Python 依赖 | `runtime/requirements.txt` 对应的公开软件包 | 安装到 `/opt/open_perception/site-packages`，各包的 `*.dist-info`、许可证和元数据随 wheel 保留 | <https://pypi.org/>、<https://docs.ultralytics.com/guides/nvidia-jetson/> |
| ROS、CUDA、TensorRT 与系统库 | 宿主挂载或容器基础环境 | 按各组件及基础环境的适用授权使用，不由本模块重新授权 | <https://www.ros.org/>、<https://developer.nvidia.com/> |

模型与运行库的来源、分发权限和适用授权需随交付材料保留。本仓库没有附带 NVIDIA 的额外商业授权或 Ultralytics 的企业授权文件。

GPU Python 依赖由容器构建脚本从公开软件源下载，版本与 SHA256 见 `runtime/requirements.txt`。cuDSS 与 CUPTI 运行库来自 NVIDIA 发布的 Python wheel，按其包内授权使用。

## 开发工具与许可证复核

`requirements-dev.txt` 中 Black、cmakelang 和 pycodestyle 仅用于开发期格式检查，不是感知推理的运行依赖。cmakelang 0.6.13 的 GPL-3.0-only 义务应按工具自身的实际分发方式处理；不能仅因使用格式化工具就认定被格式化源码采用同一许可证。若交付完整开发镜像或工具包，仍需核查是否包含这些工具。

非商用说明不替代组件许可证。对外免费发布 SDK、容器或二进制同样需要核对分发条件；AGPL 修改版本的网络交互还可能触发源码提供义务。FFS 的非商业研究用途限制与 AGPL/GPL 的源码义务是不同条件，不能相互替代。

扫描中的 `LicenseRef-scancode-proprietary-license` 是扫描器的许可分类，不是 TensorRT 的独立授权文本。以实际安装版本的 NVIDIA 协议及可再分发组件清单为准。`tqdm` 的 MIT/MPL 文件范围、ROS `launch` 与同名 PyPI 包的身份及许可需按实际包元数据核实，尚未完成逐文件复核；不据扫描名称直接认定许可。

numpy、packaging、tqdm 等包应随交付保留上游版权、许可证及必要来源说明。现有 wheel 元数据保留机制不等于已对最终交付包完成合规验收。整改状态与依据见 [依赖安全复核](DEPENDENCY_SECURITY.md)。
