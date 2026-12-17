"""保留 Ultralytics 跟踪语义，只把跟踪框及其反缩放留在 CPU。"""

import ast
import hashlib
import inspect
from pathlib import Path

import numpy as np


# 8.4.121: callback/result 索引规则已做逐帧等价测试；升级后必须重新验证。
TRACKING_SHA256 = "a0bd5e030a1a56f2e6e18857accd3bf2e5f2720ae5810178d9c4179c80a7c802"


def install_cpu_tracker():
    """首次 model.track() 前调用；不改 site-packages，不重复包装 callback。"""
    import ultralytics.trackers.track as tracking

    digest = hashlib.sha256(Path(tracking.__file__).read_bytes()).hexdigest()
    if digest != TRACKING_SHA256:
        raise RuntimeError(
            "CPU tracker 不支持当前 Ultralytics track.py: "
            f"sha256={digest}; 请重新验证兼容性，或以 "
            "cpu_tracker_boxes:=false 重启使用原 GPU 路径"
        )
    original = tracking.on_predict_postprocess_end
    if getattr(original, "_perception_cpu_tracker", False):
        return original
    tree = ast.parse(inspect.getsource(original))
    changed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.as_tensor":
            for keyword in node.keywords:
                if keyword.arg == "device" and ast.unparse(keyword.value) == "src.data.device":
                    keyword.value = ast.Constant(value="cpu")
                    changed += 1
    if changed != 1:
        raise RuntimeError(
            f"CPU tracker callback 结构不兼容: matched={changed}; "
            "可用 cpu_tracker_boxes:=false 重启回退"
        )
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    exec(compile(tree, "<perception-cpu-tracker>", "exec"), namespace)
    callback = namespace[original.__name__]
    callback._perception_cpu_tracker = True
    tracking.on_predict_postprocess_end = callback
    return callback


def unletterbox_boxes_cpu(result, r, top, left, h, w):
    """复制框后反缩放；float32 倒数乘法与原 CUDA 像素边界舍入一致。"""
    import torch

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return
    data = boxes.data.detach().cpu().numpy().copy()
    inverse_r = np.float32(1.0 / r)
    data[:, [0, 2]] = np.clip((data[:, [0, 2]] - left) * inverse_r, 0, w)
    data[:, [1, 3]] = np.clip((data[:, [1, 3]] - top) * inverse_r, 0, h)
    result.boxes = boxes.__class__(torch.from_numpy(data), boxes.orig_shape)
