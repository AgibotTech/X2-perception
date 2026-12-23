# YOLO 分割模型

**简体中文** | [English](README.md)

- `models/yolo26n-seg.pt`：原始分割权重。
- `models/yolo26n-seg.onnx`：640×640 输入的导出模型。
- `models/yolo26n-seg.engine`：适用于随包 Jetson / TensorRT 环境的 FP16 引擎，带 Ultralytics 元数据头。

模型由 Ultralytics 加载，支持分割及 ByteTrack 跟踪。对应软件版本见 [GPU 运行库说明](../runtime/README-cn.md)。Ultralytics 运行包附带 GNU AGPL v3 许可证，完整文本见 [LICENSE](LICENSE)。模型权重来源、适用授权与实际分发方式下的对应源码义务仍需核实；见[许可证与授权范围](../LICENSES-cn.md)。权重、导出模型和引擎应保留其来源与适用授权，不能因转换为 TensorRT 引擎而视为无授权限制。

## 1. 为目标 TensorRT 环境构建引擎

仅在需要运行完整感知且目标与随包引擎不兼容时考虑转换；双目首跑不加载 YOLO。脚本默认读取 `models/yolo26n-seg.onnx` 和现有 `models/yolo26n-seg.engine` 的 Ultralytics 分割元数据，不会覆盖目标文件。不要把转换成功视为获得再分发授权。

**执行位置：具备目标 GPU、TensorRT 和 Python 绑定的环境 · 仓库根目录。**

```bash
python3 tools/build_yolo_engine.py --output "$PWD/models/yolo26n-seg-local.engine"
```

成功时脚本打印输出路径。完整感知可用 `yolo_model:=` 指定容器可读的引擎绝对路径，见[使用示例](../docs/cn/usage-examples.md#1-启动完整感知)。FFS 和 LAS2-H 的双目引擎在 `engines/`，不由这个脚本构建。
