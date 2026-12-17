"""从 DynamicLayer 的轨迹点簇导出动态障碍估计(质心/尺寸/速度)。

纯 NumPy 实现, 不依赖 ROS, 便于单测。消息组装在 yolo_seg_node 里完成。
"""

import numpy as np

# 候选输出话题。必须留在 /open_perception/ 命名空间下:
# /perception/* 是闭源感知的地盘, 未经兼容性验证不得占用。
TRACKED_OBSTACLES_TOPIC = "/open_perception/tracked_obstacles"

# 速度估计的最小时间跨度。跨度过小时位移被噪声主导:
# 质心抖动约 2cm, 若跨度 0.1s 会算出 0.2m/s 的假速度。
MIN_VELOCITY_SPAN_SEC = 0.25


def estimate_velocity(history, now_sec, window_sec=0.6):
    """用时间窗内首末两端的质心位移估计水平速度。

    返回 (vx, vy, valid, span_sec, sample_count)。

    逐帧差分在 10Hz 下噪声过大, 因此取窗口两端求平均速度。窗口内的
    中间样本只用于计数, 不参与计算 —— 这是有意的: 端点差分对匀速运动
    无偏, 且比最小二乘更不容易被单帧离群质心带偏。
    """
    if not history:
        return 0.0, 0.0, False, 0.0, 0

    cutoff = float(now_sec) - float(window_sec)
    recent = [(t, c) for t, c in history if t >= cutoff]
    if len(recent) < 2:
        return 0.0, 0.0, False, 0.0, len(recent)

    t0, c0 = recent[0]
    t1, c1 = recent[-1]
    span = float(t1 - t0)
    if span < MIN_VELOCITY_SPAN_SEC:
        return 0.0, 0.0, False, 0.0, len(recent)

    vx = float(c1[0] - c0[0]) / span
    vy = float(c1[1] - c0[1]) / span
    return vx, vy, True, span, len(recent)


def obstacle_from_track(points, history, now_sec, window_sec=0.6, first_seen_sec=None):
    """把一条轨迹的点簇归纳为一个障碍估计。

    返回 dict, 字段与 TrackedObstacle.msg 对应。质心由可见表面点求得,
    因此偏向相机一侧; size 会低估被遮挡的方向。

    first_seen_sec 必须由调用方传入。不能从 history[0] 推算: 那个 deque
    被裁剪到 history_sec*2, 用它算年龄会封顶在约 1.2 秒。
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return None

    centroid = pts.mean(axis=0)
    lower = pts.min(axis=0)
    upper = pts.max(axis=0)
    size = upper - lower

    vx, vy, valid, span, count = estimate_velocity(history, now_sec, window_sec=window_sec)

    if first_seen_sec is not None:
        track_age = float(now_sec) - float(first_seen_sec)
    elif history:
        track_age = float(now_sec) - float(history[0][0])
    else:
        track_age = 0.0

    return {
        "centroid": (float(centroid[0]), float(centroid[1]), float(centroid[2])),
        "size": (float(size[0]), float(size[1]), float(size[2])),
        "velocity": (vx, vy, 0.0),
        "velocity_valid": bool(valid),
        "velocity_window_sec": float(span),
        "observation_count": int(count),
        "track_age_sec": float(max(0.0, track_age)),
        "point_count": int(len(pts)),
    }


def collect_obstacles(dynamic_layer, now_sec, window_sec=0.6):
    """遍历 DynamicLayer 的存活轨迹, 产出障碍估计列表。

    调用方应先让 dynamic_layer 完成本帧 update 与 expire。
    """
    out = []
    for track_id, (stamp, points) in dynamic_layer._tracks.items():
        history = dynamic_layer._history.get(track_id, ())
        obstacle = obstacle_from_track(
            points,
            history,
            now_sec,
            window_sec=window_sec,
            first_seen_sec=dynamic_layer._first_seen.get(track_id),
        )
        if obstacle is None:
            continue
        obstacle["track_id"] = int(track_id)
        obstacle["stamp_sec"] = float(stamp)
        out.append(obstacle)
    out.sort(key=lambda o: o["track_id"])
    return out
