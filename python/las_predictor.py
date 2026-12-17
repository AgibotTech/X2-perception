"""LAS2-H TensorRT adapter for the independent perception candidate.

The shared StereoTrtPredictor interface keeps camera and mapping callers intact.
Inputs are BGR uint8; the native path supplies RGB float32 in [0, 255]. LAS2-H
normalizes internally and returns disparity in input-image pixels.
"""

import hashlib
import importlib.util
import json
import os
import sys
import sysconfig
from pathlib import Path

import numpy as np

ENGINE_RUNTIME_ABI = "open-perception-las2h-640x288-d192-i4-v1"
RUNTIME_ABI = "open-perception-stereo-selectable-640x288-v1"
WEIGHT_SHA256 = "758585a25c3a332711f92a28ad1437e08080fb714ad1146de7cf2c01ce8479f4"


class StereoTrtPredictor:
    """Single-engine LAS2-H, 640×288, maximum disparity 192, four iterations."""

    def __init__(
        self,
        root,
        *,
        enable_timing=False,
        deployment=False,
        post_cuda_graph=True,
        allow_unvalidated=False,
    ):
        self.root = Path(root).resolve(strict=True)
        self.input_wh = (640, 288)
        self.model_key = "las"
        self.model_name = "LAS2-H I4 D192"
        self.inference_stages = ("las2h",)
        manifest = json.loads((self.root / "engines/las2h_manifest.json").read_text())
        if (
            manifest["runtime_abi"] != ENGINE_RUNTIME_ABI
            or manifest["weight_sha256"] != WEIGHT_SHA256
            or manifest["input_wh"] != [640, 288]
            or manifest["iterations"] != 4
            or manifest["max_disp"] != 192
        ):
            raise ValueError("Wrong LAS2-H engine configuration")
        engine = self.root / "engines/las2_h_fp16.engine"
        with engine.open("rb") as stream:
            digest = (
                hashlib.file_digest(stream, "sha256").hexdigest()
                if hasattr(hashlib, "file_digest")
                else self._digest(stream)
            )
        if digest != manifest["engine_sha256"]:
            raise ValueError("LAS2-H engine SHA256 mismatch")
        prefix = os.environ.get("FFSTEREO_NATIVE_PREFIX")
        install = (Path(prefix) if prefix else self.root / "native/install").resolve(strict=True)
        extension = install / "python" / ("ffstereo_trt" + sysconfig.get_config_var("EXT_SUFFIX"))
        backend = sys.modules.get("ffstereo_trt")
        if backend is None:
            spec = importlib.util.spec_from_file_location("ffstereo_trt", extension)
            backend = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(backend)
            sys.modules["ffstereo_trt"] = backend
        if Path(backend.__file__).resolve() != extension.resolve():
            raise ValueError("A different perception native module is already loaded")
        identity = backend.native_identity()
        if identity["runtime_abi"] != RUNTIME_ABI or identity["build_root"] != str(install):
            raise ValueError("LAS2-H native ABI/install prefix mismatch")
        expected_libs = {
            name: str(install / "lib" / f"libffstereo_{name}.so")
            for name in ("common", "gwc", "backends", "trt")
        }
        if identity.get("libraries") != expected_libs:
            raise ValueError("Loaded shared-library paths differ from the selected install")
        cfg = backend.StereoConfig()
        cfg.model = "las"
        cfg.width, cfg.height, cfg.max_disp, cfg.cv_group = 640, 288, 192, 8
        cfg.normalize_gwc = True  # Retained native configuration field; unused by LAS2-H.
        cfg.enable_timing = enable_timing
        cfg.enable_post_cuda_graph = post_cuda_graph
        self.backend = backend
        self.runner = backend.StereoTRT(str(engine), "", cfg, 0)
        io = {item["name"]: item for item in self.runner.engine_io()["las2h"]}
        if set(io) != {"left", "right", "disparity"}:
            raise ValueError("Unexpected LAS2-H named engine IO")
        for name in ("left", "right"):
            if (
                io[name]["shape"] != [1, 3, 288, 640]
                or io[name]["dtype"] != "DataType.FLOAT"
                or io[name]["mode"] != "TensorIOMode.INPUT"
            ):
                raise ValueError("LAS2-H requires float32 RGB NCHW input")
        if (
            io["disparity"]["shape"] != [1, 1, 288, 640]
            or io["disparity"]["mode"] != "TensorIOMode.OUTPUT"
        ):
            raise ValueError("Wrong LAS2-H disparity output")

    @staticmethod
    def _digest(stream):
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()

    def predict(self, left_bgr, right_bgr):
        for image in (left_bgr, right_bgr):
            if (
                not isinstance(image, np.ndarray)
                or image.shape != (288, 640, 3)
                or image.dtype != np.uint8
                or not image.flags.c_contiguous
            ):
                raise ValueError("Expected contiguous BGR uint8 [288,640,3]")
        disparity = self.runner.infer(left_bgr, right_bgr)
        if disparity.shape != (288, 640) or not np.isfinite(disparity).all():
            raise ValueError("Invalid LAS2-H disparity")
        return disparity
