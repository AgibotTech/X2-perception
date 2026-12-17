# YOLO 分割模型

**简体中文** | [English](README.md)

- `yolo26n-seg.pt`：原始分割权重。
- `yolo26n-seg.onnx`：640×640 输入的导出模型。
- `yolo26n-seg.engine`：适用于随包 Jetson / TensorRT 环境的 FP16 引擎，带 Ultralytics 元数据头。

模型由 Ultralytics 加载，支持分割及 ByteTrack 跟踪。对应软件版本见 [GPU 运行库说明](../runtime/README-cn.md)。Ultralytics 运行包附带 GNU AGPL v3 许可证，完整文本见 [LICENSE](LICENSE)。权重、导出模型和引擎应保留其来源与适用授权，不能因转换为 TensorRT 引擎而视为无授权限制。

需要在其他 TensorRT 环境生成引擎时，可使用 `python3 tools/build_yolo_engine.py --output /path/to/yolo26n-seg.engine`。脚本读取本目录 ONNX 和已有引擎的模型元数据，不覆盖已有目标文件。FFS 和 LAS2-H 双目引擎存放于 `engines/`。
