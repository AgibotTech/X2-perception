"""TensorRT adapter with explicit engine IO and native-library checks.

Deployment resolves native libraries from the sourced colcon install prefix and
checks the engine report, loaded ABI and actual named IO. Importing this module
does not initialize the model, CUDA or ROS. Strict offline validation additionally
checks archived acceptance manifests when deployment=False.
"""

import hashlib
import importlib.util
import json
import os
import re
import sys
import sysconfig
import threading
from pathlib import Path

import numpy as np

WEIGHT_SHA256 = "af0658f289ec840b292645f8d5538978f06e8cabaa1fd31e84acc91af268e990"
RUNTIME_ABI = "open-perception-1024x768-d192-i8-g8-v4"
CONFIGURATION = dict(
    image_size=[768, 1024], max_disp=192, valid_iters=8, cv_group=8, normalize=True
)
# One ABI record per engine image size; the module-level defaults use the
# 768x1024 reference identity. Selection follows the engine report's own
# configuration.image_size, never the caller.
ABI_RECORDS = {
    "288x640": dict(
        runtime_abi="open-perception-stereo-selectable-640x288-v1",
        configuration=dict(
            image_size=[288, 640], max_disp=192, valid_iters=8, cv_group=8, normalize=True
        ),
    ),
    "768x1024": dict(
        runtime_abi=RUNTIME_ABI,
        configuration=dict(
            image_size=[768, 1024], max_disp=192, valid_iters=8, cv_group=8, normalize=True
        ),
    ),
    "480x640": dict(
        runtime_abi="open-perception-640x480-d192-i8-g8-v4",
        configuration=dict(
            image_size=[480, 640], max_disp=192, valid_iters=8, cv_group=8, normalize=True
        ),
    ),
}
_RECORD_BY_IMAGE_SIZE = {
    tuple(record["configuration"]["image_size"]): record for record in ABI_RECORDS.values()
}
ENGINE_NAMES = ("feature_runner_fp16.engine", "post_runner_fp16.engine")
LIBRARIES = ("common", "gwc", "backends", "trt")
FEATURE_SCALES = dict(
    features_left_04=4,
    features_left_08=8,
    features_left_16=16,
    features_left_32=32,
    features_right_04=4,
    stem_2x=2,
)
_LOAD_LOCK = threading.Lock()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contained(path, parent):
    path, parent = Path(path).resolve(strict=True), Path(parent).resolve(strict=True)
    if not path.is_relative_to(parent) or not path.is_file():
        raise ValueError(f"Artifact must be a file inside {parent}: {path}")
    return path


def verify_artifact(path, expected):
    if not isinstance(expected, str) or re.fullmatch("[0-9a-f]{64}", expected) is None:
        raise ValueError(f"Invalid SHA256 for {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"Artifact drift: {path}")


def _json(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key} in {path}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs)


def record_for_configuration(configuration):
    """Select the ABI record for a report/acceptance configuration dict."""
    return _RECORD_BY_IMAGE_SIZE.get(tuple(configuration.get("image_size")))


def _record_for_configuration(configuration):
    record = record_for_configuration(configuration)
    if record is None:
        raise ValueError(f'Unsupported FFS image_size {configuration.get("image_size")}')
    return record


def _verify_configuration(document):
    if document.get("weight_sha256") != WEIGHT_SHA256:
        raise ValueError("Wrong FFS checkpoint identity")
    actual = document.get("configuration", {})
    record = _record_for_configuration(actual)
    for key, expected in record["configuration"].items():
        value = actual.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Wrong FFS configuration: {key}")
    if any(type(item) is not int for item in actual["image_size"]):
        raise ValueError("image_size must contain integers")
    return record


def _io_index(rows):
    if not isinstance(rows, list):
        raise ValueError("Named engine IO must be a list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise ValueError("Invalid named engine IO")
        name = row["name"]
        if name in result:
            raise ValueError(f"Duplicate engine IO: {name}")
        shape = row.get("shape")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(v) is not int or v <= 0 for v in shape)
        ):
            raise ValueError(f"Dynamic/invalid engine shape: {name}")
        if row.get("dtype") not in ("DataType.FLOAT", "DataType.HALF"):
            raise ValueError(f"Only FLOAT/HALF IO supported: {name}")
        if row.get("mode") not in ("TensorIOMode.INPUT", "TensorIOMode.OUTPUT"):
            raise ValueError(f"Invalid engine IO mode: {name}")
        if row.get("location") != "DEVICE":
            raise ValueError(f"Only device IO supported: {name}")
        # Additional builder annotations may exist, but these five are mandatory.
        result[name] = {key: row[key] for key in ("name", "shape", "dtype", "mode", "location")}
    return result


def validate_named_io(io, record=None):
    """Channels come from named IO; structural dimensions never relax.

    record defaults to the official 768x1024 ABI; callers with a selected engine
    report pass its record so every dimension is derived from that image size.
    """
    if record is None:
        record = ABI_RECORDS["768x1024"]
    H, W = record["configuration"]["image_size"]
    if not isinstance(io, dict) or set(io) != {"feature", "post"}:
        raise ValueError("Both feature/post named IO are required")
    feature, post = _io_index(io["feature"]), _io_index(io["post"])
    if set(feature) != {"left", "right", *FEATURE_SCALES}:
        raise ValueError("Wrong feature IO names")
    if set(post) != {*FEATURE_SCALES, "gwc_volume", "disp"}:
        raise ValueError("Wrong post IO names")
    for name in ("left", "right"):
        if (
            feature[name]["shape"] != [1, 3, H, W]
            or feature[name]["mode"] != "TensorIOMode.INPUT"
            or feature[name]["dtype"] != "DataType.FLOAT"
        ):
            raise ValueError(f"Wrong image IO: {name}")
    for name, scale in FEATURE_SCALES.items():
        src, dst = feature[name], post[name]
        shape = src["shape"]
        if len(shape) != 4 or shape != [1, shape[1], H // scale, W // scale]:
            raise ValueError(f"Wrong structural feature dimensions: {name}")
        if dst["shape"] != shape:
            raise ValueError(f"Feature/post shape mismatch: {name}")
        if src["mode"] != "TensorIOMode.OUTPUT" or dst["mode"] != "TensorIOMode.INPUT":
            raise ValueError(f"Wrong feature/post mode: {name}")
    left_shape = feature["features_left_04"]["shape"]
    if left_shape != feature["features_right_04"]["shape"] or left_shape[1] % 8:
        raise ValueError("GWC left/right channels or groups mismatch")
    if feature["stem_2x"]["shape"] != [1, 16, H // 2, W // 2]:
        raise ValueError("Wrong stem dimensions")
    if (
        post["gwc_volume"]["shape"] != [1, 8, 48, H // 4, W // 4]
        or post["gwc_volume"]["mode"] != "TensorIOMode.INPUT"
    ):
        raise ValueError("Wrong GWC dimensions/mode")
    if post["disp"]["shape"] != [1, 1, H, W] or post["disp"]["mode"] != "TensorIOMode.OUTPUT":
        raise ValueError("Wrong disparity dimensions/mode")
    return dict(feature=feature, post=post)


def _native_paths(root, *, deployment=False):
    prefix = os.environ.get("FFSTEREO_NATIVE_PREFIX") if deployment else None
    install = (Path(prefix) if prefix else Path(root) / "native" / "install").resolve(strict=True)
    root = Path(root).resolve(strict=True)
    if not prefix and not install.is_relative_to(root):
        raise ValueError("Native install must stay inside the source root")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix:
        raise ValueError("Cannot determine current Python extension ABI")
    names = [f"python/ffstereo_trt{suffix}"]
    names += [f"lib/libffstereo_{name}.so" for name in LIBRARIES]
    paths = {name: _contained(install / name, install) for name in names}
    # Renamed DSOs must resolve to exactly their prescribed path, not symlinks
    # to an earlier build elsewhere or to a different file in this root.
    if any(path != install / name for name, path in paths.items()):
        raise ValueError("Native artifacts must use exact install-relative paths")
    return install, paths


def native_identity_snapshot(root):
    """Return (do not write) the identity manifest after a fresh local build.

    Validator writes this object as root/validation/native_identity.json BEFORE
    constructing the predictor with allow_unvalidated=True. This helper hashes
    artifacts, not a claim of parity or acceptance; native import checks actual ABI.
    The ABI comes from the same engine_report.json the predictor will enforce.
    """
    install, paths = _native_paths(root)
    root = Path(root).resolve(strict=True)
    report = _json(_contained(root / "engines" / "engine_report.json", root))
    record = _verify_configuration(report)
    return dict(
        schema_version=1,
        runtime_abi=record["runtime_abi"],
        build_root=str(install),
        artifacts={name: sha256_file(path) for name, path in paths.items()},
    )


def _verify_native_manifest(root, record):
    install, paths = _native_paths(root)
    identity_path = _contained(root / "validation" / "native_identity.json", root)
    identity = _json(identity_path)
    if (
        type(identity.get("schema_version")) is not int
        or identity["schema_version"] != 1
        or identity.get("runtime_abi") != record["runtime_abi"]
        or identity.get("build_root") != str(install)
    ):
        raise ValueError("Native identity ABI/root/schema mismatch")
    artifacts = identity.get("artifacts", {})
    if set(artifacts) != set(paths):
        raise ValueError("Native identity must pin extension and exactly four native libraries")
    for name, path in paths.items():
        verify_artifact(path, artifacts[name])
    return install, paths, identity_path


def _load_native(extension_path):
    # Require the extension from the selected install prefix regardless of PYTHONPATH.
    with _LOAD_LOCK:
        backend = sys.modules.get("ffstereo_trt")
        if backend is not None:
            if Path(getattr(backend, "__file__", "")).resolve() != extension_path:
                raise ValueError("Foreign ffstereo_trt is already imported; use a fresh process")
            return backend
        spec = importlib.util.spec_from_file_location("ffstereo_trt", extension_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load native extension: {extension_path}")
        backend = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(backend)
        sys.modules["ffstereo_trt"] = backend
        return backend


def _verify_loaded_native(backend, install, paths, record):
    expected_extension = next(path for name, path in paths.items() if name.startswith("python/"))
    if Path(getattr(backend, "__file__", "")).resolve() != expected_extension:
        raise ValueError("Loaded extension is outside pinned native install")
    identity = backend.native_identity()
    if identity.get("runtime_abi") != record["runtime_abi"] or identity.get("build_root") != str(
        install
    ):
        raise ValueError("Loaded native ABI/build root mismatch")
    expected_libs = {name: str(paths[f"lib/libffstereo_{name}.so"]) for name in LIBRARIES}
    if identity.get("libraries") != expected_libs:
        raise ValueError("Loaded shared-library paths differ from pinned native install")


class StereoTrtPredictor:
    """Exact BGR input and unscaled full-resolution disparity in pixel units.

    allow_unvalidated is an explicit OFFLINE VALIDATION ONLY escape hatch, not a
    live launch option. It skips only acceptance.json, never identity/hash/config.
    """

    # Deployment keeps actual ABI/IO checks; historical hash/acceptance gates are offline only.

    def __init__(
        self,
        root,
        *,
        allow_unvalidated=False,
        enable_timing=False,
        post_cuda_graph=True,
        deployment=False,
    ):
        if (
            type(allow_unvalidated) is not bool
            or type(enable_timing) is not bool
            or type(post_cuda_graph) is not bool
        ):
            raise TypeError("Validation/timing flags must be booleans")
        self.root = Path(root).resolve(strict=True)
        self.allow_unvalidated = allow_unvalidated
        report_path = _contained(self.root / "engines" / "engine_report.json", self.root)
        report = _json(report_path)
        record = _verify_configuration(report)
        self.expected_io = validate_named_io(report.get("io"), record)
        if set(report.get("artifacts", {})) != set(ENGINE_NAMES):
            raise ValueError("Engine report must pin exactly two engine plans")
        engine_paths = {}
        for name in ENGINE_NAMES:
            path = _contained(self.root / "engines" / name, self.root / "engines")
            verify_artifact(path, report["artifacts"][name])
            engine_paths[name] = path
        if deployment:
            install, paths = _native_paths(self.root, deployment=True)
        else:
            install, paths, identity_path = _verify_native_manifest(self.root, record)
        if not deployment and not allow_unvalidated:
            acceptance_path = _contained(
                self.root / "validation" / "cloud_acceptance.json", self.root
            )
            acceptance = _json(acceptance_path)
            if (
                type(acceptance.get("schema_version")) is not int
                or acceptance["schema_version"] != 1
                or acceptance.get("pass_all") is not True
            ):
                raise ValueError("Offline acceptance pass_all=true required before live use")
            if (
                acceptance.get("scope") != "stride4_cloud_only"
                or acceptance.get("cloud_half_pixel_mismatch_total") != 0
                or acceptance.get("consumption")
                != dict(
                    stride=4,
                    near_m=0.2,
                    far_m=10.0,
                    edge_k=3,
                    edge_tau=0.05,
                    isolated_only=True,
                    preview_mode="none",
                )
            ):
                raise ValueError("Exact point-cloud consumption acceptance required")
            for name in ("stereo_geometry.py", "stereo_preprocess.py"):
                verify_artifact(
                    self.root / "live" / name,
                    acceptance.get("consumer_source_sha256", {}).get(name),
                )
            _verify_configuration(acceptance)
            verify_artifact(report_path, acceptance.get("engine_report_sha256"))
            verify_artifact(identity_path, acceptance.get("native_identity_sha256"))
        extension = next(path for name, path in paths.items() if name.startswith("python/"))
        backend = _load_native(extension)
        _verify_loaded_native(backend, install, paths, record)
        cfg = backend.StereoConfig()
        cfg.model = "ffs"
        cfg.enable_post_cuda_graph = post_cuda_graph
        H, W = record["configuration"]["image_size"]
        cfg.height, cfg.width, cfg.max_disp, cfg.cv_group = H, W, 192, 8
        cfg.normalize_gwc, cfg.enable_timing = True, enable_timing
        runner = backend.StereoTRT(
            str(engine_paths[ENGINE_NAMES[0]]), str(engine_paths[ENGINE_NAMES[1]]), cfg, 0
        )
        actual_io = validate_named_io(runner.engine_io(), record)
        if actual_io != self.expected_io:
            raise ValueError("Actual engine named IO differs from SHA-pinned report")
        self.backend = backend
        self.runner = runner
        self.input_wh = (W, H)
        self.model_key = "ffs"
        self.model_name = "FFS I8 D192"
        self.inference_stages = ("feature", "gwc", "post")

    def _validate_image(self, image):
        H, W = self.input_wh[1], self.input_wh[0]
        if (
            not isinstance(image, np.ndarray)
            or image.shape != (H, W, 3)
            or image.dtype != np.uint8
            or not image.flags.c_contiguous
        ):
            raise ValueError(f"Expected C-contiguous BGR uint8 [{H},{W},3]; no resize/cast")

    def predict(self, left_bgr, right_bgr):
        self._validate_image(left_bgr)
        self._validate_image(right_bgr)
        disparity = self.runner.infer(left_bgr, right_bgr)
        H, W = self.input_wh[1], self.input_wh[0]
        if (
            not isinstance(disparity, np.ndarray)
            or disparity.shape != (H, W)
            or disparity.dtype != np.float32
            or not disparity.flags.c_contiguous
        ):
            raise ValueError(f"Native output must be C-contiguous float32 [{H},{W}]")
        if not np.isfinite(disparity).all():
            raise ValueError("Native output contains nonfinite disparities")
        return disparity
