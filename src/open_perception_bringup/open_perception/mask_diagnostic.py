"""掩膜诊断图: 把静态层的三道排除画成互不重叠的颜色。

半透明叠加看不清边界, 而掩膜缺口(丢脚/丢头)正好发生在边界上。这里用
纯色区分三层, 便于直接看出每一道排除各自贡献了什么:

  绿  原始 YOLO 掩膜        —— 网络真正分出来的
  黄  膨胀补上的一圈        —— dynamic_exclusion_dilate_px
  青  仍进入静态层的像素    —— 漏网的会在这里显形

红色层(footprint_mask)是可选的额外排除层, 当前流水线不使用。
"""

import numpy as np

COLOR_CORE = (0, 220, 0)  # 绿: 原始掩膜
COLOR_DILATE = (0, 210, 210)  # 黄: 膨胀环
COLOR_FOOTPRINT = (0, 0, 235)  # 红: 足迹过滤
COLOR_STATIC = (200, 200, 0)  # 青: 进入静态层
ALPHA = 0.55


def build_mask_diagnostic(
    image, core_mask, wide_mask, footprint_mask=None, static_mask=None, alpha=ALPHA
):
    """按优先级涂色, 后涂的不覆盖先涂的, 保证三层互不重叠。

    core_mask:      原始 YOLO 掩膜(未膨胀)
    wide_mask:      膨胀后的掩膜
    footprint_mask: 额外排除层, 当前未使用, 可为 None
    static_mask:    实际进入静态层的像素, 可为 None
    """
    view = np.asarray(image).copy()
    core = np.asarray(core_mask, dtype=bool)
    wide = np.asarray(wide_mask, dtype=bool)

    # 优先级从高到低: 先涂的赢。核心掩膜是网络的原始输出, 必须始终可见;
    # 足迹层是最外圈的补充排除, 只在没被前面涂过的地方显形。
    layers = [(core, COLOR_CORE), (wide & ~core, COLOR_DILATE)]
    if footprint_mask is not None:
        layers.append((np.asarray(footprint_mask, dtype=bool), COLOR_FOOTPRINT))
    if static_mask is not None:
        layers.append((np.asarray(static_mask, dtype=bool), COLOR_STATIC))

    painted = np.zeros(core.shape, dtype=bool)
    for mask, color in layers:
        if mask.shape != core.shape:
            raise ValueError(f"mask 尺寸不一致: {mask.shape} vs {core.shape}")
        sel = mask & ~painted
        if not sel.any():
            continue
        view[sel] = ((1.0 - alpha) * view[sel] + alpha * np.asarray(color)).astype(np.uint8)
        painted |= sel
    return view


def mask_row_profile(mask):
    """逐行统计掩膜像素数, 用于定位上下边界的缺口。

    返回 (top_row, bottom_row, counts)。丢脚时 bottom_row 会明显高于
    人在图像中的实际下沿。
    """
    counts = np.asarray(mask, dtype=bool).sum(axis=1)
    rows = np.nonzero(counts)[0]
    if not len(rows):
        return None, None, counts
    return int(rows[0]), int(rows[-1]), counts
