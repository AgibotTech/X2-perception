"""带 TTL 的动态目标栅格，避免人员永久写入静态地图。"""

from collections import deque

import numpy as np


class DynamicLayer:
    def __init__(self, geometry, ttl_sec=0.8, history_sec=0.6):
        self.geometry = geometry
        self.ttl_sec = float(ttl_sec)
        # 速度估计的时间窗。10Hz 下逐帧差分噪声过大, 取约 0.6 秒窗口
        # 用首末两端求位移更稳。
        self.history_sec = float(history_sec)
        self._tracks = {}
        # {track_id: deque[(stamp_sec, centroid_xyz)]}。只存质心不存全部点,
        # 避免长时间跟踪时内存增长。
        self._history = {}
        # {track_id: 首次观测时间}。不能从 _history 推算: 那个 deque 会被
        # 裁剪到 history_sec*2, 用它算年龄会封顶在约 1.2 秒。
        self._first_seen = {}

    def update(self, track_id, points, stamp_sec):
        points = np.asarray(points, dtype=np.float32)
        if track_id < 0 or points.size == 0:
            return
        key = int(track_id)
        stamp = float(stamp_sec)
        self._tracks[key] = (stamp, points.copy())
        self._first_seen.setdefault(key, stamp)

        # 质心历史用于速度估计。时间戳用 float64: ROS 纪元秒约 1.8e9,
        # float32 在该量级分辨率不足。
        history = self._history.setdefault(key, deque())
        history.append((stamp, points.mean(axis=0).astype(np.float64)))
        # 丢弃窗口外样本, 留一倍余量以免边界抖动
        cutoff = stamp - self.history_sec * 2.0
        while history and history[0][0] < cutoff:
            history.popleft()

    def expire(self, stamp_sec):
        cutoff = float(stamp_sec) - self.ttl_sec
        self._tracks = {
            track_id: value for track_id, value in self._tracks.items() if value[0] >= cutoff
        }
        # 历史必须同步清理, 否则 track_id 被 BoT-SORT 回收复用时,
        # 新目标会继承旧目标的质心历史, 算出错误的速度。
        self._history = {
            track_id: hist for track_id, hist in self._history.items() if track_id in self._tracks
        }
        # 首次观测时间同理: 留着会让复用 ID 的新目标一出现就报出很大的年龄。
        self._first_seen = {
            track_id: stamp
            for track_id, stamp in self._first_seen.items()
            if track_id in self._tracks
        }

    def rasterize(self, center, stamp_sec):
        self.expire(stamp_sec)
        occupied = np.zeros((self.geometry.size, self.geometry.size), dtype=bool)
        for _, points in self._tracks.values():
            i, j = self.geometry.world_to_grid(points[:, 0], points[:, 1], center)
            valid = (i >= 0) & (i < self.geometry.size) & (j >= 0) & (j < self.geometry.size)
            occupied[i[valid], j[valid]] = True
        return occupied
