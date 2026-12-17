# YOLO segmentation models

**English** | [简体中文](README-cn.md)

- `yolo26n-seg.pt`: original segmentation weights.
- `yolo26n-seg.onnx`: exported model with a 640×640 input.
- `yolo26n-seg.engine`: FP16 engine for the bundled Jetson / TensorRT environment, with an Ultralytics metadata header.

Ultralytics loads the model for segmentation and ByteTrack tracking. Matching software versions are in the [GPU runtime notes](../runtime/README.md). The Ultralytics runtime ships under GNU AGPL v3; see [LICENSE](LICENSE) for the full text. Weights, exported models, and engines must keep their provenance and applicable licensing; converting to a TensorRT engine does not remove usage restrictions.

To generate an engine for another TensorRT environment, run `python3 tools/build_yolo_engine.py --output /path/to/yolo26n-seg.engine`. The script reads the ONNX in this directory and the model metadata of an existing engine, and does not overwrite an existing target. FFS and LAS2-H stereo engines live in `engines/`.
