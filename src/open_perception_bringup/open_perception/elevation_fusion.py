"""CUDA 高程/语义栅格融合及滚动地图历史管理。"""

from collections import deque

import numpy as np

from open_perception.grid_layout import GridGeometry, roll_array


def estimate_ground_z(points, percentile=10.0):
    """本帧静态点高度的第percentile百分位数, 作为地面基准的单帧原始估计
    (未做跨帧平滑)。points 应已不含动态点(上游按像素排除)。
    空/全无效时返回 None。"""
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return None
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if not len(points):
        return None
    return float(np.percentile(points[:, 2], percentile))


def prepare_scene_points(
    points,
    ground_z=None,
    obstacle_height=0.15,
    max_height_above_ground=None,
    dynamic=None,
    ground_model=None,
):
    """清理场景点，返回 (points, ground_z, obstacle, dynamic)。

    dynamic 是逐点的动态标记(person 等)。给出时会与 points 同步过滤，
    并且 **ground_z 只用静态点估计** —— 地面是静态世界的属性，不能因为
    有人走近相机、动态点占比变大就把整幅图的地面基准抬高，那会改变所有
    格子的障碍判定。
    """
    points = np.asarray(points, dtype=np.float32)
    dynamic = (
        np.zeros(len(points), dtype=bool) if dynamic is None else np.asarray(dynamic, dtype=bool)
    )
    if dynamic.shape != (len(points),):
        raise ValueError(
            f"dynamic 长度必须与点数一致: dynamic={dynamic.shape} " f"points={len(points)}"
        )
    empty = (
        np.empty((0, 3), np.float32),
        ground_z,
        np.empty(0, dtype=bool),
        np.empty(0, dtype=bool),
    )
    if points.size == 0:
        return empty
    finite = np.isfinite(points).all(axis=1)
    points, dynamic = points[finite], dynamic[finite]
    if not len(points):
        return empty
    if ground_model is not None:
        reference, inside = ground_model.reference(points)
        keep = inside
        if max_height_above_ground is not None:
            keep = keep & (
                ~np.isfinite(reference)
                | (points[:, 2] <= reference + float(max_height_above_ground))
            )
        points, dynamic = points[keep], dynamic[keep]
        obstacle = ground_model.classify(points, obstacle_height) == 1
        return points, None, obstacle, dynamic
    if ground_z is None:
        static_z = points[~dynamic, 2]
        ground_z = float(np.percentile(static_z if len(static_z) else points[:, 2], 10.0))
    if max_height_above_ground is not None:
        keep = points[:, 2] <= ground_z + float(max_height_above_ground)
        points, dynamic = points[keep], dynamic[keep]
    obstacle = points[:, 2] > ground_z + float(obstacle_height)
    return points, ground_z, obstacle, dynamic


class ElevationFusion:
    def __init__(self, geometry=None, obstacle_height=0.15):
        from open_perception.cuda_map import CudaMap

        self._cuda = CudaMap()
        self._cuda_snapshot = None
        self.geometry = geometry or GridGeometry()
        self.obstacle_height = float(obstacle_height)
        shape = (self.geometry.size, self.geometry.size)
        self.center = None
        self.elevation = np.full(shape, np.nan, np.float32)
        self.variance = np.full(shape, np.inf, np.float32)
        self.semantic_score = np.zeros(shape, np.float32)
        self.freespace_score = np.zeros(shape, np.float32)
        # 每格最后一次被观测的时间戳。ROS 纪元秒约 1.8e9，float32 分辨率
        # 只有约 128 秒，必须用 float64。
        self.last_seen = np.full(shape, -np.inf, np.float64)
        # 该格当前高程是否由动态目标(person)写入。用于人离开后立即改写而
        # 不是卡尔曼融合，避免留下衰减中的人形凸起。
        self.dynamic_written = np.zeros(shape, dtype=bool)
        # 地面高度基准的滑动中位数窗口, 见 smooth_ground_z()。
        self._ground_z_window = 5
        self._ground_z_history = deque(maxlen=5)
        self._ground_z_smoothed = None
        self.terrain = {}
        # Continuous representative positions preserve sub-cell frame motion.
        self.position_x = np.full(shape, np.nan, np.float64)
        self.position_y = np.full(shape, np.nan, np.float64)
        shared = self._cuda.shared_state(self.geometry.size)
        if shared is not None:
            names = (
                "elevation",
                "variance",
                "semantic_score",
                "freespace_score",
                "last_seen",
                "position_x",
                "position_y",
            )
            for name, view in zip(names, shared):
                view[...] = getattr(self, name)
                setattr(self, name, view)

    def reset(self, center=None):
        """Discard history when the inter-frame pose is unavailable/discontinuous."""
        self._cuda_snapshot = None
        self.center = None if center is None else self.geometry.snap_center(*center)
        self.elevation.fill(np.nan)
        self.variance.fill(np.inf)
        self.semantic_score.fill(0.0)
        self.freespace_score.fill(0.0)
        self.last_seen.fill(-np.inf)
        self.dynamic_written.fill(False)
        self.position_x.fill(np.nan)
        self.position_y.fill(np.nan)
        self.terrain = {}
        self._ground_z_history.clear()
        self._ground_z_smoothed = None

    def reframe(self, center, rotation, translation):
        """Transform map history between gravity-aligned robot poses.

        rotation/translation map old coordinates to new coordinates. Only yaw
        rotations preserve this height-field representation. Continuous cell
        representative positions accumulate even sub-cell motion before rasterizing.
        Collisions prefer newer observations, then higher surfaces; uncovered cells
        remain unknown. Heights follow the frame's vertical translation too.
        """
        self._cuda_snapshot = None
        if self.center is None:
            self.move(center)
            return
        rotation = np.asarray(rotation, np.float64)
        translation = np.asarray(translation, np.float64)
        if (
            rotation.shape != (3, 3)
            or translation.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(translation).all()
            or not np.allclose(rotation[2], (0.0, 0.0, 1.0), atol=1e-5)
            or not np.allclose(rotation[:, 2], (0.0, 0.0, 1.0), atol=1e-5)
        ):
            raise ValueError("Height-map reframe requires a finite yaw-only rotation")
        new_center = self.geometry.snap_center(*center)
        n = self.geometry.size
        valid = np.isfinite(self.position_x) & np.isfinite(self.position_y)
        oi, oj = np.nonzero(valid)
        old_xy = np.column_stack((self.position_x[oi, oj], self.position_y[oi, oj]))
        new_xy = old_xy @ rotation[:2, :2].T + translation[:2]
        ni, nj = self.geometry.world_to_grid(new_xy[:, 0], new_xy[:, 1], new_center)
        inside = (ni >= 0) & (ni < n) & (nj >= 0) & (nj < n)
        oi, oj, ni, nj, new_xy = oi[inside], oj[inside], ni[inside], nj[inside], new_xy[inside]
        keys = ni.astype(np.int64) * n + nj
        order = np.lexsort((self.elevation[oi, oj], self.last_seen[oi, oj], keys))
        ordered = keys[order]
        last = np.r_[ordered[1:] != ordered[:-1], True] if len(order) else np.empty(0, bool)
        winners = order[last]
        oi, oj, ni, nj, new_xy = oi[winners], oj[winners], ni[winners], nj[winners], new_xy[winners]

        def sample(layer, fill, height=False):
            out = np.full_like(layer, fill)
            out[ni, nj] = layer[oi, oj]
            if height:
                finite = np.isfinite(out)
                out[finite] += translation[2]
            return out

        self.elevation[...] = sample(self.elevation, np.nan, height=True)
        self.variance[...] = sample(self.variance, np.inf)
        self.semantic_score[...] = sample(self.semantic_score, 0.0)
        self.freespace_score[...] = sample(self.freespace_score, 0.0)
        self.last_seen[...] = sample(self.last_seen, -np.inf)
        self.dynamic_written[...] = sample(self.dynamic_written, False)
        self.position_x.fill(np.nan)
        self.position_y.fill(np.nan)
        self.position_x[ni, nj] = new_xy[:, 0]
        self.position_y[ni, nj] = new_xy[:, 1]
        self.terrain = {
            name: sample(
                layer,
                0.0 if name == "ground_confidence" else np.nan,
                height=(name == "ground_elevation"),
            )
            for name, layer in self.terrain.items()
        }
        self._ground_z_history = deque(
            (z + float(translation[2]) for z in self._ground_z_history),
            maxlen=self._ground_z_history.maxlen,
        )
        if self._ground_z_smoothed is not None:
            self._ground_z_smoothed += float(translation[2])
        self.center = new_center

    def smooth_ground_z(self, raw_ground_z, window=5):
        """滑动中位数平滑地面高度基准。

        换掉原来的 EMA(alpha=0.06, 时间常数约1.1s): EMA 分不清"单帧噪声尖峰"
        和"真实的地面基准变化", 把两者一起按同一个时间常数拖住。代价是转身
        换视野时(近景→远景、平地→坡道)真实的 ground_z 变化要等 ~1.1s 才跟上,
        这期间 obstacle = z > ground_z + 0.15 的判定全错 —— 新视野地面比旧的
        高时, 大片正常地面被判成障碍, 也就是实测到的"转过去要等一秒才恢复"。

        中位数对两者的处理是分开的: 单帧尖峰在窗口里永远是少数派, 直接被丢弃
        (比 EMA 的"按比例混入"更彻底); 而真实变化只要占满窗口一半就成为新的
        中位数, window=5 时 3 帧跟上, 约 0.25s(12Hz 实测处理率)。

        raw_ground_z=None(本帧没有静态点可估计)时保留上次的值, 不入窗口。
        """
        if raw_ground_z is None:
            return self._ground_z_smoothed
        if self._ground_z_window != window:
            # 窗口大小变了(参数动态改), 重建 deque 保留已有样本
            self._ground_z_window = int(window)
            self._ground_z_history = deque(self._ground_z_history, maxlen=max(1, int(window)))
        self._ground_z_history.append(float(raw_ground_z))
        self._ground_z_smoothed = float(np.median(self._ground_z_history))
        return self._ground_z_smoothed

    def move(self, center):
        self._cuda_snapshot = None
        center = self.geometry.snap_center(*center)
        if self.center is None:
            self.center = center
            return
        # world_to_grid 的 i 随 center 增大而增大, roll_array(+k) 把 i 处的值移到
        # i+k, 因此位移必须是 (new - old)/res。写成 (old - new) 会让地图在移动时
        # 朝反方向滚动, 造成拖影。
        di = int(round((center[0] - self.center[0]) / self.geometry.resolution))
        dj = int(round((center[1] - self.center[1]) / self.geometry.resolution))
        if di or dj:
            self.elevation[...] = roll_array(self.elevation, di, dj, np.nan)
            self.variance[...] = roll_array(self.variance, di, dj, np.inf)
            self.semantic_score[...] = roll_array(self.semantic_score, di, dj, 0.0)
            self.freespace_score[...] = roll_array(self.freespace_score, di, dj, 0.0)
            self.last_seen[...] = roll_array(self.last_seen, di, dj, -np.inf)
            self.dynamic_written[...] = roll_array(self.dynamic_written, di, dj, False)
            self.position_x[...] = roll_array(self.position_x, di, dj, np.nan)
            self.position_y[...] = roll_array(self.position_y, di, dj, np.nan)
            self.terrain = {
                name: roll_array(layer, di, dj, 0.0 if name == "ground_confidence" else np.nan)
                for name, layer in self.terrain.items()
            }
            self.center = center

    def decay(self, factor=0.98, variance_grow=0.002):
        self._cuda_snapshot = None
        self.semantic_score *= factor
        self.freespace_score *= factor
        # variance 缓慢增长，防止静止时格子被永久冻结
        # 以 measurement_variance=0.01 为基准，约 5 秒后 gain 恢复到 ~50%
        finite = np.isfinite(self.variance)
        self.variance[finite] = np.minimum(self.variance[finite] + variance_grow, 0.1)

    def expire(self, stamp_sec, ttl_sec=1.0):
        """清除 ttl_sec 内未再被观测到的格子，避免旧观测无限期留存。

        stale 条件用"高程有限 OR 分数非零"而非仅"高程有限"——后者会漏掉
        高程已被上一轮 expire 清为 NaN 但 semantic_score 仍 >= 1.0 的格子
        (典型场景: 人路过时身后被遮挡的格子分数堆积后再没有自由空间观测进来
        抵消, 导致 gridmap 里出现跟随人移动的"遮挡条"障碍)。
        """
        self._cuda_snapshot = None
        if ttl_sec is None or ttl_sec <= 0.0:
            return
        aged = (float(stamp_sec) - self.last_seen) > float(ttl_sec)
        stale = aged & (
            np.isfinite(self.elevation)
            | (self.semantic_score != 0.0)
            | (self.freespace_score != 0.0)
        )
        if not stale.any():
            return
        self.elevation[stale] = np.nan
        self.variance[stale] = np.inf
        self.semantic_score[stale] = 0.0
        self.freespace_score[stale] = 0.0
        self.last_seen[stale] = -np.inf
        self.dynamic_written[stale] = False
        self.position_x[stale] = np.nan
        self.position_y[stale] = np.nan
        for name, layer in self.terrain.items():
            layer[stale] = 0.0 if name == "ground_confidence" else np.nan

    def update(
        self,
        points,
        ground_z=None,
        measurement_variance=0.01,
        max_height_above_ground=None,
        stamp_sec=None,
        dynamic=None,
        confidence=1.0,
        ground_model=None,
    ):
        """Aggregate and fuse one observation through the CUDA runtime."""
        if self.center is None:
            return
        self._cuda_snapshot = None
        self._cuda.update(
            self,
            points,
            ground_model,
            dynamic,
            stamp_sec,
            confidence,
            measurement_variance,
            max_height_above_ground,
            ground_z,
        )

    def snapshot(self):
        if self._cuda_snapshot is not None:
            return tuple(self._cuda_snapshot[0][:3])
        semantic = np.full(self.elevation.shape, np.nan, np.float32)
        semantic[self.freespace_score >= 1.0] = 1.0
        semantic[self.semantic_score >= 1.0] = 2.0
        freespace = np.full(self.elevation.shape, np.nan, np.float32)
        freespace[self.freespace_score >= 1.0] = 1.0
        return self.elevation.copy(), semantic, freespace
