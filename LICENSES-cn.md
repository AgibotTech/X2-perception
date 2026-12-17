# 许可证与授权范围

**简体中文** | [English](LICENSES.md)

本文件是 perception 模块的许可入口，记录各组件的现有声明和原文位置，不对整个模块授予统一许可证。详细的依赖与随包说明见 [THIRD_PARTY_NOTICES-cn.md](THIRD_PARTY_NOTICES-cn.md)。

根目录 [LICENSE](LICENSE) 采用木兰宽松许可证第 2 版，**仅覆盖 AgiBot 原创的代码与文档**；
FFS 原生代码、Patchwork++、LiteAnyStereoV2、Ultralytics YOLO 等第三方部分仍适用各自许可。
根 LICENSE 的存在不改变下文各组件尚待确认的事项，也不构成对第三方代码的重新授权。

## 自研代码与文档

自研部分的对外授权尚待确认。`open_perception_msgs` 的包字段为 `Proprietary`；`open_perception_bringup` 的包字段指向第三方声明。保留这些现有字段，不将第三方声明解读为对整个包的授权。

## 第三方代码、模型和引擎

| 范围 | 现有记录 | 原文位置 | 公开前需确认 |
|---|---|---|---|
| Fast-FoundationStereo 原生推理代码 | NVIDIA 许可证第 3.3 条将受覆盖作品及其衍生作品的用途限定为非商业研究。再分发受覆盖作品时，附完整许可证并保留原有声明。 | [native/LICENSE.txt](native/LICENSE.txt) | 按第 3.3 条执行，不得商用 |
| FFS 双引擎：`feature_runner_fp16.engine`、`post_runner_fp16.engine` | 引擎报告记录权重指纹与导出信息，不是授权证明。 | [engines/engine_report.json](engines/engine_report.json) | 原始权重是否适用上述许可，以及导出引擎能否随 SDK 再分发，仍待确认 |
| LiteAnyStereoV2 LAS2-H 模型与权重：`las2_h_fp16.engine`、`las2h_manifest.json` | MIT，Copyright (c) 2025 Junpeng Jing。上游 `TomTomTommi/LiteAnyStereo` commit `8c97bd4c4da3712c2ac60003a23201dfdb5935f4`；权重 `LAS2_H.pth` 来自 Hugging Face `tomtomtommi/LiteAnyStereoV2`，同样标注 MIT。SHA256 与 `las2h_manifest.json` 的 `weight_sha256` 一致 | [licenses/LiteAnyStereoV2-LICENSE](licenses/LiteAnyStereoV2-LICENSE) | 确认随包引擎的再分发符合 MIT 条款并保留版权声明 |
| Patchwork++ 地面分割源码 | BSD-2-Clause 原文，保留原始版权和许可声明。 | [ground/LICENSE](ground/LICENSE) | 区分上游源码与本模块其他代码，不把此许可扩大到整个模块 |
| Ultralytics 运行包及 YOLO 模型资产 | 运行包许可记录为 GNU AGPL v3；随库的 `.pt`、`.onnx`、`.engine` 见模型说明。 | [models/LICENSE](models/LICENSE)、[models/README-cn.md](models/README-cn.md) | 核实具体权重的来源与适用授权，以及实际分发方式下的对应源码等义务；附许可文本本身不代表已满足这些义务 |

## 运行依赖与交付

Python 依赖按实际 wheel 版本保留许可与元数据；ROS、CUDA、TensorRT 等遵循各组件的适用条款，参见运行环境说明。发布源码、安装包或容器镜像前，应分别检查其中实际包含的资产、许可证、版权及适用声明。保留原始许可证的位置和内容，不因模型格式转换而推定获得额外授权。

本文件记录的是现有材料与待办，不代表已完成发布审核。GitHub 不一定会将混合许可说明识别为单一的标准许可证。
