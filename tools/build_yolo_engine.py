"""Build the supplied YOLO ONNX with TensorRT and retain Ultralytics metadata."""

import argparse
import json
from pathlib import Path
import struct


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=root / "models/yolo26n-seg.onnx")
    parser.add_argument("--metadata-engine", type=Path, default=root / "models/yolo26n-seg.engine")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    with args.metadata_engine.open("rb") as stream:
        size = struct.unpack("<I", stream.read(4))[0]
        if not 0 < size < 1_000_000:
            raise ValueError("Invalid Ultralytics metadata size")
        metadata = stream.read(size)
    if json.loads(metadata).get("task") != "segment":
        raise ValueError("Expected segmentation model metadata")
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse(args.onnx.read_bytes()):
        raise RuntimeError(
            "\n".join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors))
        )
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 * 1024)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(struct.pack("<I", len(metadata)))
        stream.write(metadata)
        stream.write(engine)
    print(args.output)


if __name__ == "__main__":
    main()
