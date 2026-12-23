# YOLO segmentation models

**English** | [简体中文](README-cn.md)

- `models/yolo26n-seg.pt`: original segmentation weights.
- `models/yolo26n-seg.onnx`: exported model with a 640×640 input.
- `models/yolo26n-seg.engine`: FP16 engine for the bundled Jetson / TensorRT environment, with an Ultralytics metadata header.

Ultralytics loads the model for segmentation and ByteTrack tracking. Matching software versions are in the [GPU runtime notes](../runtime/README.md). The Ultralytics runtime ships under GNU AGPL v3; see [LICENSE](LICENSE) for the full text. The provenance and authorization of the weights and corresponding source obligations under the actual distribution model still need verification; see [Licenses and authorization scope](../LICENSES.md). Weights, exported models, and engines must keep their provenance and applicable licensing; converting to a TensorRT engine does not remove usage restrictions.

## 1. Build an engine for the target TensorRT environment

Consider conversion only if you need full perception and the bundled engine is incompatible with the target. The stereo first run does not load YOLO. By default the script reads `models/yolo26n-seg.onnx` and the Ultralytics segmentation metadata from the existing `models/yolo26n-seg.engine`. It does not overwrite the target. A successful conversion does not grant redistribution rights.

**Run in an environment with the target GPU, TensorRT and its Python bindings · repository root.**

```bash
python3 tools/build_yolo_engine.py --output "$PWD/models/yolo26n-seg-local.engine"
```

On success the script prints the output path. For full perception, pass the absolute, container-readable path via `yolo_model:=`; see [Usage examples](../docs/en/usage-examples.md#1-start-the-full-pipeline). FFS and LAS2-H stereo engines are in `engines/` and are not built by this script.
