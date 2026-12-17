#!/usr/bin/env python3
"""YOLO26n-seg + ByteTrack，异步处理最新一帧并按需发布调试图。"""
import os

# OpenBLAS 默认吃满 8 核, Orin NX 上与 executor/GIL/DDS 抢核实测慢 45%
# (2 线程 12.99Hz vs 8 线程 8.96Hz)。必须在 numpy 导入前设置。
# setdefault: 外部已显式设置时不覆盖。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
# torch/libgomp 的 OMP 线程池同款坑: 默认 8 线程, 小并行区之间忙等自旋,
# 实测白烧 ~0.35 核(线程级采样: 除主线程/worker 外还有 34% 的幽灵线程)。
# 必须在 torch/numpy 导入前设置才会生效于线程池创建。
os.environ.setdefault("OMP_NUM_THREADS", "2")
# libgomp 默认 GOMP_SPINCOUNT 很大: 频繁的小并行区(每帧 NMS)之间线程
# 不睡而是自旋等下一个区, 限 2 线程后剩下的那个 OMP 线程实测稳定烧 ~38%。
# PASSIVE 让它区外睡眠(futex 唤醒, 微秒级), 饱和机器上纯赚。
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import threading
import time
import math
import traceback
import json
from array import array as byte_array
from collections import deque

import cv2
import numpy as np

# cv2 有自己的线程池(默认全核), resize/dilate 只在小图上跑, 多线程纯开销。
cv2.setNumThreads(2)
import rclpy
import tf2_ros
from grid_map_msgs.msg import GridMap
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header
from nav_msgs.msg import OccupancyGrid
from open_perception.planar_outputs import occupancy_message, person_markers
from visualization_msgs.msg import MarkerArray

from open_perception.dynamic_layer import DynamicLayer
from open_perception.elevation_fusion import (
    ElevationFusion,
    estimate_ground_z,
    prepare_scene_points,
)
from open_perception.local_ground import GroundConfig, estimate_local_ground
from open_perception.grid_layout import GridGeometry
from open_perception.grid_map_builder import (
    GRID_MAP_TOPIC,
    build_grid_map_message,
)
from open_perception.image_utils import image_to_bgr, image_to_numpy, stamp_ns
from open_perception.map_snapshot import build_map_snapshot
from open_perception.mask_diagnostic import build_mask_diagnostic
from open_perception.qos_profiles import (
    DEBUG_QOS,
    INTERNAL_QOS,
    LATCHED_QOS,
    SENSOR_OUTPUT_QOS,
)
from open_perception.semantic_point_cloud import build_semantic_point_cloud
from open_perception.obstacle_markers import (
    MARKERS_TOPIC,
    build_obstacle_markers,
)
from open_perception.tracked_obstacles import (
    TRACKED_OBSTACLES_TOPIC,
    collect_obstacles,
)
from open_perception_msgs.msg import TrackedObstacle, TrackedObstacleArray
from open_perception.semantic_projection import (
    dynamic_exclusion_mask,
    dynamic_label_image,
    instance_points,
    quaternion_matrix,
    resize_masks,
    resize_masks_gpu,
    scene_points,
)


_READ_ONLY_PARAMETERS = {
    "geometry_mapping_enabled",
    "ground_geometry_backend",
    "fixed_frame",
    "ground_model_mode",
    "ground_sensor_height_m",
    "ground_patch_size_m",
    "ground_fit_tolerance_m",
    "ground_min_cells",
    "ground_seed_radius_m",
    "ground_connect_height_m",
    "ground_extrapolation_m",
    "ground_max_fit_slope_deg",
    "ground_max_slope_deg",
    "ground_max_step_m",
    "ground_max_roughness_m",
    "publish_ground_layers",
    "image_topic",
    "depth_topic",
    "camera_info_topic",
    "model_path",
    "out_topic",
    "semantic_points_topic",
    "grid_map_topic",
    "grid_map_length_m",
    "grid_map_resolution_m",
    "mask_diagnostic_topic",
    "imgsz",
    "conf",
    "iou",
    "tracker",
    "projection_stride",
    "scene_projection_stride",
    "dynamic_exclusion_dilate_px",
    "min_depth_m",
    "max_depth_m",
    "max_static_height_above_ground_m",
    "obstacle_height_m",
    "target_fps",
    "depth_wait_timeout_sec",
    "elevation_ttl_sec",
    "elevation_include_dynamic",
    "separate_dynamic_obstacles",
    "tracked_obstacles_topic",
    "velocity_window_sec",
    "obstacle_markers_topic",
    "obstacle_marker_lifetime_sec",
    "gpu_preprocess",
    "cpu_tracker_boxes",
    "publish_planar_outputs",
}
_COLORS = np.asarray(
    [
        (0, 220, 80),
        (0, 160, 255),
        (255, 100, 0),
        (220, 0, 220),
    ],
    dtype=np.uint8,
)


class YoloSegNode(Node):
    def __init__(self):
        super().__init__("yolo_seg_node")
        self.declare_parameter(
            "image_topic",
            "/open_perception/image",
        )
        self.declare_parameter(
            "depth_topic",
            "/open_perception/depth",
        )
        self.declare_parameter(
            "camera_info_topic",
            "/open_perception/camera_info",
        )
        self.declare_parameter(
            "model_path",
            str(
                Path(get_package_share_directory("open_perception_bringup"))
                / "models/yolo26n-seg.engine"
            ),
        )
        self.declare_parameter("out_topic", "/open_perception/yolo_seg_image")
        # 掩膜诊断图: 原始掩膜/膨胀环/足迹过滤分别用纯色区分, 便于
        # 定位掩膜缺口(丢脚、丢头)。半透明叠加看不清边界。
        self.declare_parameter("publish_mask_diagnostic", False)
        self.declare_parameter(
            "mask_diagnostic_topic",
            "/open_perception/debug/mask_diagnostic",
        )
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("conf", 0.4)
        self.declare_parameter("iou", 0.45)
        # bytetrack: botsort 的全图光流 GMC 在 Orin 上 80-97ms/帧(比推理还贵,
        # 曾因此单帧 104ms 丢 85%); bytetrack 实测 10-17ms。
        self.declare_parameter("tracker", "bytetrack.yaml")
        # 已验证主线：跟踪框留在 CPU，关闭后重启可回退原 GPU 框路径。
        self.declare_parameter("cpu_tracker_boxes", True)
        # 图像一到就上 GPU 做 letterbox, 跳过 ultralytics 的 CPU 预处理。
        # 实测 pre 10.05ms -> 2.32ms; 一致性: 同类别框 IoU>=0.98,
        # 置信度 max|diff| 0.0055, 掩膜不一致 0.0053%。
        # 置 false 可随时退回 CPU 路径做 A/B。
        self.declare_parameter("latency_trace", False)
        self._latency_trace = bool(self.get_parameter("latency_trace").value)
        self.declare_parameter("gpu_preprocess", True)
        self.declare_parameter("publish_debug", False)
        self.declare_parameter("publish_semantic_points", False)
        self.declare_parameter(
            "semantic_points_topic",
            "/open_perception/debug/semantic_points",
        )
        self.declare_parameter("semantic_points_max_points", 200_000)
        self.declare_parameter("geometry_mapping_enabled", True)
        self.geometry_mapping_enabled = bool(self.get_parameter("geometry_mapping_enabled").value)
        self.declare_parameter("publish_grid_map", False)
        self.declare_parameter("publish_planar_outputs", False)
        self.declare_parameter("grid_map_topic", GRID_MAP_TOPIC)
        self.declare_parameter("fixed_frame", "base_link")
        self.declare_parameter("grid_map_length_m", 8.0)
        self.declare_parameter("grid_map_resolution_m", 0.05)
        self.declare_parameter("projection_stride", 2)
        # scene 点数按 stride² 缩减: 960×576/16≈18k 点(stride2 是 ~73k),
        # scene 段耗时大致线性于点数, 实测 stride2 在满载 Orin 上 86-95ms
        # 是最大瓶颈; stride4 采样间隔在 4m 处 ~2cm, 仍细于 5cm 栅格分辨率。
        # 注意: 在 _READ_ONLY_PARAMETERS 里, 改了必须重启进程。
        self.declare_parameter("scene_projection_stride", 4)
        # stride=6 时采样格间隔为6px；膨胀半径必须至少覆盖一个采样间隔，
        # 否则行人掩膜边缘的混合深度会漏进静态层，沿运动轨迹留下障碍条带。
        self.declare_parameter("dynamic_exclusion_dilate_px", 8)
        self.declare_parameter("min_depth_m", 0.3)
        self.declare_parameter("max_depth_m", 5.0)
        self.declare_parameter("max_static_height_above_ground_m", 1.7)
        # 高出地面基准多少算障碍。0.10 实测在本场地不稳(地面噪声与缓坡
        # 被判成障碍), 保持 0.15; 要调低需先给 ground_z 加时序平滑。
        self.declare_parameter("obstacle_height_m", 0.15)
        # Local mode uses one shared terrain model in point preparation and fusion.
        # Legacy percentile parameters below are used only in explicit legacy mode.
        self.declare_parameter("ground_model_mode", "legacy")
        self.declare_parameter("ground_geometry_backend", "cpu")
        self.declare_parameter("ground_sensor_height_m", 1.17)
        self.declare_parameter("publish_ground_layers", False)
        for key, value in GroundConfig().__dict__.items():
            self.declare_parameter("ground_" + key, value)
        # ground_z 跨帧滑动中位数窗口长度(帧), 见 elevation_fusion.smooth_ground_z()。
        # 运行时可调(每次用 get_parameter 现场读, 不缓存), 方便现场
        # ros2 param set 对比"平滑滞后"跟"模型/位姿本身在旋转时的偏差"
        # 到底哪个是"转动时高程普遍变高"的主因, 不用重新部署代码。
        # 1=完全不平滑(纯用当帧原始值), 窗口越大抗尖峰越强、跟随真实变化越慢
        # (跟上需要窗口过半的帧数: window=5 约 3 帧 ≈0.25s @12Hz)。
        # 换掉原来的 EMA(alpha=0.06 时间常数约1.1s): EMA 会把"单帧噪声"和
        # "转身换视野导致的真实 ground_z 变化"按同一时间常数一起拖住,
        # 实测表现为转过去后约 1 秒内大片地面被误判成障碍。
        self.declare_parameter("ground_z_median_window", 5)
        # 帧间角速度(围绕任意轴的总转动速率, rad/s)超过 full_trust 之后开始
        # 给 elevation_fusion 的更新降权、到 zero_trust 时降到 min_weight
        # 的下限(留一点信任, 不完全归零)——旋转快时立体深度在运动模糊下更
        # 容易出错, 按帧降权直接从根上抑制"转快了更容易堆积误判", 比要求
        # 整体转慢更精准, 不影响静止/慢速时的判定质量。全部运行时可调。
        self.declare_parameter("full_trust_angular_rate", 0.05)
        self.declare_parameter("zero_trust_angular_rate", 1.5)
        self.declare_parameter("min_confidence_weight", 0.05)
        # 目标处理帧率(Hz)。0 = 不限流, 处理完就抓最新帧。
        #
        # 为什么需要它: 相机 10Hz(周期 100ms), 而单帧处理约 80-97ms、p95 到
        # 130ms。只要偶尔超过 100ms 就得跳过下一帧, 节拍在"跳1帧"和"跳2帧"
        # 之间摇摆, 输出帧率抖动(实测 6.8Hz 但间隔 100/200ms 混杂)。
        # 主动限流到一个够得上的帧率, 输出反而稳定 —— 对导航来说等间隔的
        # 8Hz 比抖动的 6.8Hz 更有用(位置外推的时间基准是稳的)。
        self.declare_parameter("target_fps", 0.0)
        # YOLO 收到图像即开始检测，与 FFS 深度计算并行。
        # 三维投影等待同时间戳深度；超时丢弃该帧，避免阻塞后续处理。
        self.declare_parameter("depth_wait_timeout_sec", 0.5)
        # 静态栅格记忆时长: 超过该时间未再被观测的格子会被清除,
        # 避免机器人转身后旧观测无限期留在图上。<=0 表示永久保留。
        self.declare_parameter("elevation_ttl_sec", 0.5)
        # person 是否写入 elevation 层。写入时人所在格的高程反映人体高度，
        # 但 semantic/freespace 仍然只由静态点决定。
        self.declare_parameter("elevation_include_dynamic", True)
        # False: every scene point uses the same elevation/occupancy/free update.
        # Tracking remains independent; its masks and tracks do not split the map.
        self.declare_parameter("separate_dynamic_obstacles", True)
        self.declare_parameter("publish_tracked_obstacles", False)
        self.declare_parameter(
            "tracked_obstacles_topic",
            TRACKED_OBSTACLES_TOPIC,
        )
        # 速度估计时间窗。10Hz 下逐帧差分噪声过大, 取窗口两端求位移。
        self.declare_parameter("velocity_window_sec", 0.6)
        # Foxglove/RViz 的 3D 面板只渲染内置 schema, 自定义消息不会被画出来,
        # 因此可视化单独发一路 MarkerArray。
        self.declare_parameter("publish_obstacle_markers", False)
        self.declare_parameter("obstacle_markers_topic", MARKERS_TOPIC)
        self.declare_parameter("obstacle_marker_lifetime_sec", 0.5)

        get = lambda name: self.get_parameter(name).value  # noqa: E731
        self.model_path = str(get("model_path"))
        self.imgsz = int(get("imgsz"))
        self.conf = float(get("conf"))
        self.iou = float(get("iou"))
        self.tracker = str(get("tracker"))
        self.cpu_tracker_boxes = bool(get("cpu_tracker_boxes"))
        self.gpu_preprocess = bool(get("gpu_preprocess"))
        self.fixed_frame = str(get("fixed_frame"))
        self.projection_stride = int(get("projection_stride"))
        self.scene_projection_stride = int(get("scene_projection_stride"))
        self.dynamic_exclusion_dilate_px = int(get("dynamic_exclusion_dilate_px"))
        self.min_depth_m = float(get("min_depth_m"))
        self.max_depth_m = float(get("max_depth_m"))
        self.max_static_height_above_ground_m = float(get("max_static_height_above_ground_m"))
        self.separate_dynamic_obstacles = bool(get("separate_dynamic_obstacles"))
        self.elevation_ttl_sec = float(get("elevation_ttl_sec"))
        self.elevation_include_dynamic = bool(get("elevation_include_dynamic"))
        self.target_fps = float(get("target_fps"))
        if self.target_fps < 0.0:
            raise ValueError("target_fps 不能为负")
        self._min_frame_interval = 0.0 if self.target_fps <= 0.0 else 1.0 / self.target_fps
        self._last_taken_mono = None
        self._throttled = 0
        self.depth_wait_timeout_sec = float(get("depth_wait_timeout_sec"))
        if self.depth_wait_timeout_sec <= 0.0:
            raise ValueError("depth_wait_timeout_sec 必须大于 0")
        self.velocity_window_sec = float(get("velocity_window_sec"))
        self.obstacle_marker_lifetime_sec = float(get("obstacle_marker_lifetime_sec"))
        if self.velocity_window_sec <= 0.0:
            raise ValueError("velocity_window_sec 必须大于 0")
        if self.projection_stride <= 0 or self.scene_projection_stride <= 0:
            raise ValueError("投影 stride 必须大于 0")
        if self.dynamic_exclusion_dilate_px < 0:
            raise ValueError("dynamic_exclusion_dilate_px 不能小于 0")
        self.semantic_points_max_points = int(get("semantic_points_max_points"))
        if self.semantic_points_max_points <= 0:
            raise ValueError("semantic_points_max_points 必须大于 0")
        self.dynamic_classes = {0}
        grid_length = float(get("grid_map_length_m"))
        if not math.isfinite(grid_length) or not 0.1 <= grid_length <= 50.0:
            raise ValueError("grid_map_length_m must be finite and in 0.1..50 metres")
        grid_resolution = float(get("grid_map_resolution_m"))
        if not math.isfinite(grid_resolution) or not 0.01 <= grid_resolution <= 1.0:
            raise ValueError("grid_map_resolution_m must be finite and in 0.01..1 metres")
        self.grid_geometry = GridGeometry(length=grid_length, resolution=grid_resolution)
        self.elevation_fusion = (
            ElevationFusion(
                self.grid_geometry,
                obstacle_height=float(get("obstacle_height_m")),
            )
            if self.geometry_mapping_enabled
            else None
        )
        self._body_map_pose = None
        if self.separate_dynamic_obstacles:
            raise ValueError(
                "CUDA map requires uniform obstacle processing "
                "(separate_dynamic_obstacles=false)"
            )
        self.ground_model_mode = str(get("ground_model_mode"))
        self.publish_ground_layers = bool(get("publish_ground_layers"))
        if self.ground_model_mode not in ("local", "legacy", "patchwork"):
            raise ValueError("ground_model_mode must be local, legacy or patchwork")
        self.patchwork_ground = None
        self._last_ground_profile = None
        if self.ground_model_mode == "patchwork" and self.geometry_mapping_enabled:
            from open_perception.patchwork_ground import PatchworkGround

            geometry_backend = str(get("ground_geometry_backend"))
            if geometry_backend not in ("cpu", "cuda"):
                raise ValueError("ground_geometry_backend must be cpu or cuda")
            self.patchwork_ground = PatchworkGround(
                float(get("ground_sensor_height_m")), geometry_backend
            )
        self.ground_config = GroundConfig(
            **{key: get("ground_" + key) for key in GroundConfig.__dataclass_fields__}
        )
        if self.ground_config.patch_size_m < 3 * grid_resolution:
            raise ValueError("ground_patch_size_m must cover at least 3 map cells")
        self.get_logger().info(
            f"Ground model={self.ground_model_mode}, patch={self.ground_config.patch_size_m}m, "
            f"slope_limit={self.ground_config.max_slope_deg}deg, "
            f"step_limit={self.ground_config.max_step_m}m, "
            f"roughness_limit={self.ground_config.max_roughness_m}m; unsupported=unknown"
        )
        self.dynamic_layer = DynamicLayer(
            self.grid_geometry,
            history_sec=float(get("velocity_window_sec")),
        )
        if self.model_path.endswith(".engine") and self.imgsz != 640:
            raise ValueError("静态 YOLO TensorRT engine 只允许 imgsz=640")

        self._condition = threading.Condition()
        self._latest_image = None
        self._depth_by_stamp = {}
        self._image_recv_times = {}  # stamp_ns -> monotonic receive time
        self._camera_info = None
        self._stopping = False
        self._publish_debug = bool(get("publish_debug"))
        self._publish_semantic_points = bool(get("publish_semantic_points"))
        self._publish_grid_map = bool(get("publish_grid_map"))
        self._publish_planar_outputs = bool(get("publish_planar_outputs"))
        self._publish_tracked_obstacles = bool(get("publish_tracked_obstacles"))
        self._publish_obstacle_markers = bool(get("publish_obstacle_markers"))
        self._received = 0
        self._processed = 0
        self._dropped = 0
        self._infer_times = deque(maxlen=200)
        self._worker_times = deque(maxlen=200)
        self._convert_times = deque(maxlen=200)
        self._gpu_input_times = deque(maxlen=200)
        self._model_call_times = deque(maxlen=200)
        self._unletterbox_times = deque(maxlen=200)
        self._post_times = deque(maxlen=200)
        self._points_times = deque(maxlen=200)
        self._queue_delays = deque(maxlen=200)
        self._scene_times = deque(maxlen=200)
        self._recv_delays = deque(maxlen=200)  # 采集->YOLO收到
        self._scene_point_counts = deque(maxlen=200)
        # scene 段细分: dyn_label/scene_pts/move/ground_z/prepare/person_stack/fusion
        self._scene_stage_times = deque(maxlen=200)
        self._grid_map_times = deque(maxlen=200)
        self._obstacle_times = deque(maxlen=200)
        self._obstacle_counts = deque(maxlen=200)
        self._ages = deque(maxlen=200)
        # model.track() 内部细分: ultralytics 自带 result.speed 只覆盖
        # preprocess/inference/postprocess(NMS+mask解码), 不含 BoT-SORT
        # 跟踪本身的耗时, tracker 用 elapsed_ms 减去这三项反推。
        self._speed_pre = deque(maxlen=200)
        self._speed_infer = deque(maxlen=200)
        self._speed_post = deque(maxlen=200)
        # resize_masks 单独计时 + 当帧掩膜数(判断是否过 GPU/CPU 交叉点 N≈7)
        self._resize_mask_times = deque(maxlen=200)
        self._mask_counts = deque(maxlen=200)
        self._track_unattributed_times = deque(maxlen=200)
        self._box_times = deque(maxlen=200)
        self._tf_times = deque(maxlen=200)
        self._instance_times = deque(maxlen=200)
        self._snapshot_times = deque(maxlen=200)
        self._depth_wait_times = deque(maxlen=200)
        self._depth_timeouts = 0
        self._last_error_log = 0.0
        self.latest_result = None
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self._tf_node = rclpy.create_node("perception_latest_tf", use_global_arguments=False)
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self._tf_node,
            spin_thread=True,
            qos=QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self._latest_tf_report = 0.0
        self.get_logger().info(
            "TF mode=latest; dedicated TF receiver, BEST_EFFORT depth=10; image timestamps retained"
        )
        # 帧间角速度估计用的上一帧位姿, 见 _angular_rate()。
        self._prev_pose_for_rate = None

        self.occupancy_pub = self.person_markers_pub = None
        if self._publish_planar_outputs:
            self.occupancy_pub = (
                self.create_publisher(
                    OccupancyGrid, "/open_perception/occupancy_grid", SENSOR_OUTPUT_QOS
                )
                if self.geometry_mapping_enabled
                else None
            )
            self.person_markers_pub = self.create_publisher(
                MarkerArray, "/open_perception/person_markers", SENSOR_OUTPUT_QOS
            )
        self.debug_pub = self.create_publisher(Image, str(get("out_topic")), DEBUG_QOS)
        self._publish_mask_diagnostic = bool(get("publish_mask_diagnostic"))
        self.mask_diagnostic_pub = self.create_publisher(
            Image, str(get("mask_diagnostic_topic")), DEBUG_QOS
        )
        self.semantic_points_pub = self.create_publisher(
            PointCloud2,
            str(get("semantic_points_topic")),
            SENSOR_OUTPUT_QOS,
        )
        self.grid_map_pub = (
            self.create_publisher(
                GridMap,
                str(get("grid_map_topic")),
                SENSOR_OUTPUT_QOS,
            )
            if self.geometry_mapping_enabled
            else None
        )
        self.tracked_obstacles_pub = self.create_publisher(
            TrackedObstacleArray,
            str(get("tracked_obstacles_topic")),
            SENSOR_OUTPUT_QOS,
        )
        self.obstacle_markers_pub = self.create_publisher(
            MarkerArray,
            str(get("obstacle_markers_topic")),
            DEBUG_QOS,
        )
        self.create_subscription(
            CameraInfo,
            str(get("camera_info_topic")),
            self._on_camera_info,
            LATCHED_QOS,
        )
        # 图像回调立即唤醒检测线程，深度回调只缓存同时间戳数据。
        # 这样分割与双目推理可并行，投影时再关联深度。
        self.create_subscription(Image, str(get("image_topic")), self._on_image, INTERNAL_QOS)
        self.create_subscription(Image, str(get("depth_topic")), self._on_depth, INTERNAL_QOS)
        self.add_on_set_parameters_callback(self._on_parameters)
        if not self.geometry_mapping_enabled and any(
            (
                self._publish_grid_map,
                self._publish_semantic_points,
                self._publish_tracked_obstacles,
                self._publish_obstacle_markers,
                self._publish_mask_diagnostic,
            )
        ):
            raise ValueError(
                "Semantic-only mode publishes debug images and person markers; geometry outputs belong to the CUDA threshold map publisher"
            )
        self._worker = threading.Thread(target=self._run_worker, name="yolo-inference", daemon=True)
        self._worker.start()
        self.get_logger().info(
            f"YOLO异步节点已启动: model={self.model_path}, imgsz={self.imgsz}, "
            f"conf={self.conf}, iou={self.iou}, publish_debug={self._publish_debug}, "
            f"publish_semantic_points={self._publish_semantic_points}, "
            f"publish_grid_map={self._publish_grid_map}, "
            f"publish_tracked_obstacles={self._publish_tracked_obstacles}, "
            f"publish_obstacle_markers={self._publish_obstacle_markers}, "
            f"gpu_preprocess={self.gpu_preprocess}"
        )

    def _on_parameters(self, parameters):
        publish_debug = self._publish_debug
        publish_semantic_points = self._publish_semantic_points
        publish_grid_map = self._publish_grid_map
        publish_tracked_obstacles = self._publish_tracked_obstacles
        publish_obstacle_markers = self._publish_obstacle_markers
        publish_mask_diagnostic = self._publish_mask_diagnostic
        for parameter in parameters:
            if (
                not self.geometry_mapping_enabled
                and parameter.value
                and parameter.name
                in {
                    "publish_grid_map",
                    "publish_semantic_points",
                    "publish_tracked_obstacles",
                    "publish_obstacle_markers",
                    "publish_mask_diagnostic",
                }
            ):
                return SetParametersResult(
                    successful=False, reason="Output is owned by geometry mapping in this mode"
                )
            if parameter.name in _READ_ONLY_PARAMETERS:
                return SetParametersResult(
                    successful=False,
                    reason=f"{parameter.name} 只能在启动时设置",
                )
            if parameter.name == "publish_debug":
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False,
                        reason="publish_debug 必须是 bool",
                    )
                publish_debug = bool(parameter.value)
            if parameter.name == "publish_semantic_points":
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False,
                        reason="publish_semantic_points 必须是 bool",
                    )
                publish_semantic_points = bool(parameter.value)
            if parameter.name == "publish_grid_map":
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False,
                        reason="publish_grid_map 必须是 bool",
                    )
                publish_grid_map = bool(parameter.value)
            if parameter.name == "publish_tracked_obstacles":
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False,
                        reason="publish_tracked_obstacles 必须是 bool",
                    )
                publish_tracked_obstacles = bool(parameter.value)
            if parameter.name == "publish_obstacle_markers":
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False,
                        reason="publish_obstacle_markers 必须是 bool",
                    )
                publish_obstacle_markers = bool(parameter.value)
            if parameter.name == "publish_mask_diagnostic":
                if parameter.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False,
                        reason="publish_mask_diagnostic 必须是 bool",
                    )
                publish_mask_diagnostic = bool(parameter.value)
        with self._condition:
            self._publish_debug = publish_debug
            self._publish_semantic_points = publish_semantic_points
            self._publish_grid_map = publish_grid_map
            self._publish_tracked_obstacles = publish_tracked_obstacles
            self._publish_obstacle_markers = publish_obstacle_markers
            self._publish_mask_diagnostic = publish_mask_diagnostic
        return SetParametersResult(successful=True)

    def _on_camera_info(self, msg):
        with self._condition:
            self._camera_info = msg

    def _on_image(self, image_msg):
        with self._condition:
            self._received += 1
            self._image_recv_times[stamp_ns(image_msg.header)] = time.monotonic()
            # 源时间戳属于 ROS system-time 纪元，不能与 monotonic 相减。
            # 这里用同一 ROS clock 计算采集到回调的年龄；进程内部等待仍用 monotonic。
            msg_ns = stamp_ns(image_msg.header)
            ros_now_ns = self.get_clock().now().nanoseconds
            capture_to_recv = (ros_now_ns - msg_ns) / 1e6
            self._recv_delays.append(capture_to_recv)
            if self._latest_image is not None:
                self._dropped += 1
            self._latest_image = image_msg
            self._condition.notify_all()

    def _on_depth(self, depth_msg):
        with self._condition:
            stamp = stamp_ns(depth_msg.header)
            self._depth_by_stamp[stamp] = depth_msg
            # 清理长期未被取走的深度: 如果对应图像已经被"取最新"策略丢弃
            # (worker还没来得及取就被更新的图覆盖), 这个深度永远不会被
            # _wait_for_depth 取走, 不清理会在字典里无限堆积。1.0s 远大于
            # 正常的检测+等深度耗时, 足够宽松, 不会误清掉正常在等的条目。
            cutoff = stamp - 1_000_000_000
            for stale in [s for s in self._depth_by_stamp if s < cutoff]:
                del self._depth_by_stamp[stale]
            self._condition.notify_all()

    def _take_latest_image(self):
        """取最新一帧图像。设了 target_fps 时按目标周期节流。

        节流放在取帧处而不是丢弃处: 距上次取帧不足一个周期时继续等, 让
        _on_image 用更新的帧覆盖 _latest_image, 于是拿到的始终是最新数据,
        只是取的时机按固定节拍。这样输出间隔稳定, 且不会处理过期帧。
        """
        with self._condition:
            while not self._stopping:
                if self._latest_image is None:
                    self._condition.wait()
                    continue
                if self._min_frame_interval <= 0.0:
                    break
                now = time.monotonic()
                if self._last_taken_mono is None:
                    break
                waited = now - self._last_taken_mono
                if waited >= self._min_frame_interval:
                    break
                # 还没到下一个节拍: 等剩余时间, 期间新帧会覆盖旧帧
                self._throttled += 1
                self._condition.wait(timeout=self._min_frame_interval - waited)
            if self._stopping:
                return None
            item = self._latest_image
            self._latest_image = None
            self._last_taken_mono = time.monotonic()
            # 清理旧的接收时间戳（与 _on_depth 的清理逻辑对应）
            stamp = stamp_ns(item.header)
            cutoff = stamp - 1_000_000_000
            for stale in [s for s in self._image_recv_times if s < cutoff]:
                del self._image_recv_times[stale]
            return item

    def _wait_for_depth(self, stamp, timeout_sec):
        """等这一帧(按图像时间戳)对应的深度到齐。检测通常比等深度先跑完,
        真实等待时间接近0; timeout_sec 只是兜底, 防止FFS掉帧时无限期占住
        worker 线程。"""
        deadline = time.monotonic() + timeout_sec
        with self._condition:
            while stamp not in self._depth_by_stamp and not self._stopping:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(timeout=remaining)
            if self._stopping:
                return None
            return self._depth_by_stamp.pop(stamp, None)

    @staticmethod
    def _to_bgr(msg):
        return image_to_bgr(msg)

    def _letterbox_params(self, h, w):
        """复刻 ultralytics LetterBox(auto=False) 的几何, 供 GPU 预处理与坐标反变换共用。

        与 ultralytics/data/augment.py: LetterBox.get_params() 逐行对应,
        包括 round(dh/2 - 0.1) 这个偏移 —— 差一个像素框就对不上。
        """
        s = self.imgsz
        r = min(s / h, s / w)
        new_w, new_h = round(w * r), round(h * r)
        dw, dh = s - new_w, s - new_h
        top, left = round(dh / 2 - 0.1), round(dw / 2 - 0.1)
        return r, new_w, new_h, top, left

    def _gpu_preprocess(self, image, encoding):
        """图像一到就上 GPU 做 letterbox, 跳过 ultralytics 的 CPU 预处理。

        ⚠️ predictor.preprocess() 里 `if not_tensor: im /= 255` —— 传 tensor 时
        它**不做归一化**, 必须自己除。漏了就是喂 0-255 给期望 0-1 的网络。
        """
        import torch

        h, w = image.shape[:2]
        r, new_w, new_h, top, left = self._letterbox_params(h, w)
        bottom, right = (self.imgsz - new_h) - top, (self.imgsz - new_w) - left
        x = torch.from_numpy(image).to("cuda:0", non_blocking=True)
        x = x.permute(2, 0, 1).unsqueeze(0).float()
        x = torch.nn.functional.interpolate(
            x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=False
        )
        x = torch.nn.functional.pad(x, (left, right, top, bottom), value=114.0)
        if encoding == "bgr8":
            x = x.flip(1)
        elif encoding != "rgb8":
            raise ValueError(f"GPU 预处理只支持 rgb8/bgr8: {encoding}")
        return x / 255.0

    @staticmethod
    def _as_bgr(image, encoding):
        if encoding == "rgb8":
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if encoding == "bgr8":
            return image.copy()
        raise ValueError(f"无法转为 BGR: {encoding}")

    def _unletterbox_boxes(self, result, h, w):
        """把框从 640x640 letterbox 坐标系变回原图坐标。

        传 tensor 时 ultralytics 不知道原图尺寸, 不会替你反缩放 ——
        不做这步框会差几百像素(纯缩放关系, 检测本身是对的)。

        ⚠️ 必须 clone 后整体替换, 不能对 boxes.xyxy 原地改: 它是
        self.data[:, :4] 的视图, 而 data 是 InferenceMode 下产生的推理张量,
        原地写会间歇抛 "Inplace update to inference tensor outside
        InferenceMode is not allowed"(取决于 ultralytics 内部是否缓存,
        跑几十帧才触发一次, 很容易漏测)。
        """
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return
        r, _, _, top, left = self._letterbox_params(h, w)
        if self.cpu_tracker_boxes:
            from open_perception.cpu_tracker import unletterbox_boxes_cpu

            unletterbox_boxes_cpu(result, r, top, left, h, w)
            return
        data = boxes.data.clone()
        data[:, [0, 2]] = ((data[:, [0, 2]] - left) / r).clamp(0, w)
        data[:, [1, 3]] = ((data[:, [1, 3]] - top) / r).clamp(0, h)
        result.boxes = boxes.__class__(data, boxes.orig_shape)

    def _run_worker(self):
        try:
            if self.cpu_tracker_boxes:
                from open_perception.cpu_tracker import install_cpu_tracker

                install_cpu_tracker()
            from ultralytics import YOLO

            import torch

            # OMP_NUM_THREADS 环境变量应已覆盖; 这里显式再设一次, 防 torch
            # 在 import 早于 env 生效的路径下用默认 8 线程。
            torch.set_num_threads(2)

            model = YOLO(self.model_path)
            self.get_logger().info(f"跟踪框主线: cpu_tracker_boxes={self.cpu_tracker_boxes}")
        except Exception as exc:
            self.get_logger().fatal(f"加载YOLO模型失败: {exc}")
            rclpy.try_shutdown()
            return

        while True:
            image_msg = self._take_latest_image()
            if image_msg is None:
                return
            try:
                worker_started = time.perf_counter()
                taken_mono = time.monotonic()
                taken_age = self._message_age_ms(image_msg)
                with self._condition:
                    recv_time = self._image_recv_times.get(stamp_ns(image_msg.header))
                queue_ms = (
                    (taken_mono - recv_time) * 1000.0 if recv_time is not None else float("nan")
                )
                self._queue_delays.append(queue_ms)
                if self.gpu_preprocess:
                    image = image_to_numpy(image_msg)
                    image_encoding = image_msg.encoding
                    if image_encoding == "mono8":
                        image = self._to_bgr(image_msg)
                        image_encoding = "bgr8"
                else:
                    image = self._to_bgr(image_msg)
                    image_encoding = "bgr8"
                with self._condition:
                    camera_info = self._camera_info
                if camera_info is None:
                    raise ValueError("尚未收到校正 CameraInfo")
                if (
                    camera_info.width != image_msg.width
                    or camera_info.height != image_msg.height
                    or camera_info.header.frame_id != image_msg.header.frame_id
                ):
                    raise ValueError("校正 CameraInfo 与图像尺寸或 frame_id 不一致")

                convert_ms = (time.monotonic() - taken_mono) * 1000.0
                self._convert_times.append(convert_ms)
                started = time.perf_counter()
                model_input = (
                    self._gpu_preprocess(image, image_encoding) if self.gpu_preprocess else image
                )
                input_ready = time.perf_counter()
                result = model.track(
                    model_input,
                    persist=True,
                    tracker=self.tracker,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=self.iou,
                    device="cuda:0",
                    verbose=False,
                )[0]
                model_done = time.perf_counter()
                if self.gpu_preprocess:
                    self._unletterbox_boxes(result, image.shape[0], image.shape[1])
                unletterbox_done = time.perf_counter()
                elapsed_ms = (unletterbox_done - started) * 1000.0
                gpu_input_ms = (input_ready - started) * 1000.0
                model_call_ms = (model_done - input_ready) * 1000.0
                unletterbox_ms = (unletterbox_done - model_done) * 1000.0
                self._gpu_input_times.append(gpu_input_ms)
                self._model_call_times.append(model_call_ms)
                self._unletterbox_times.append(unletterbox_ms)
                speed = getattr(result, "speed", None) or {}
                pre_ms = float(speed.get("preprocess", 0.0))
                infer_ms = float(speed.get("inference", 0.0))
                post_ms = float(speed.get("postprocess", 0.0))
                self._speed_pre.append(pre_ms)
                self._speed_infer.append(infer_ms)
                self._speed_post.append(post_ms)
                self._track_unattributed_times.append(
                    max(0.0, elapsed_ms - pre_ms - infer_ms - post_ms)
                )

                # 检测跑完了才等深度: 理想情况下 FFS 那边的 infer+depth+filter
                # 跟这里的检测同时进行, 等到这里应该已经到齐, 等待时间接近0。
                depth_wait_started = time.perf_counter()
                depth_msg = self._wait_for_depth(
                    stamp_ns(image_msg.header), self.depth_wait_timeout_sec
                )
                self._depth_wait_times.append((time.perf_counter() - depth_wait_started) * 1000.0)
                if depth_msg is None:
                    self._depth_timeouts += 1
                    now = time.monotonic()
                    if now - self._last_error_log >= 5.0:
                        self.get_logger().error(
                            f"等深度超时(>{self.depth_wait_timeout_sec:.2f}s)，丢弃这一帧，"
                            f"继续处理后续帧"
                        )
                        self._last_error_log = now
                    continue
                if depth_msg.header.frame_id != image_msg.header.frame_id:
                    raise ValueError("图像/深度 frame_id 不一致")

                depth = image_to_numpy(depth_msg)
                if depth_msg.encoding != "32FC1" or depth.shape != image.shape[:2]:
                    raise ValueError(
                        f"深度必须为同尺寸32FC1: image={image.shape[:2]} "
                        f"depth={depth.shape} encoding={depth_msg.encoding}"
                    )

                post_started = time.perf_counter()
                self._handle_result(
                    image_msg, depth, camera_info, image, image_encoding, result, elapsed_ms
                )
                post_ms = (time.perf_counter() - post_started) * 1000.0
                self._post_times.append(post_ms)
                worker_ms = (time.perf_counter() - worker_started) * 1000.0
                self._worker_times.append(worker_ms)
                if self.ground_model_mode == "patchwork" and self._last_ground_profile is not None:
                    self.get_logger().info(
                        "GROUND_TIMING "
                        + json.dumps(
                            dict(
                                self._last_ground_profile,
                                stamp_ns=stamp_ns(image_msg.header),
                                model_call_ms=model_call_ms,
                                yolo_track_ms=elapsed_ms,
                                post_ms=post_ms,
                                worker_ms=worker_ms,
                                taken_age_ms=taken_age,
                                convert_ms=convert_ms,
                                gpu_input_ms=gpu_input_ms,
                                depth_wait_ms=self._depth_wait_times[-1],
                                age_ms=self._message_age_ms(image_msg),
                                queue_ms=queue_ms,
                            )
                        )
                    )
                    self._last_ground_profile = None
                if self._latency_trace:
                    self.get_logger().info(
                        f"LATENCY stamp={stamp_ns(image_msg.header)} "
                        f"taken_age={taken_age} queue={queue_ms:.3f} "
                        f"convert={convert_ms:.3f} gpu_input={gpu_input_ms:.3f} "
                        f"model_call={model_call_ms:.3f} "
                        f"unletterbox={unletterbox_ms:.3f} track={elapsed_ms:.3f} "
                        f"depth_wait={self._depth_wait_times[-1]:.3f} "
                        f"post={post_ms:.3f} worker={worker_ms:.3f} "
                        f"age={self._message_age_ms(image_msg)}"
                    )
                if self._processed == 1 or self._processed % 20 == 0:
                    self._log_performance()
            except Exception as exc:
                now = time.monotonic()
                if now - self._last_error_log >= 5.0:
                    self.get_logger().error(
                        f"YOLO单帧处理失败，继续处理后续帧: {exc}\n{traceback.format_exc()}"
                    )
                    self._last_error_log = now

    def _handle_semantic_outputs(
        self,
        msg,
        depth,
        camera_info,
        image,
        encoding,
        names,
        xyxy,
        classes,
        confs,
        track_ids,
        masks,
        elapsed_ms,
    ):
        """Publish current detections without updating or waiting for geometry maps."""
        if self.person_markers_pub is not None and self.person_markers_pub.get_subscription_count():
            rotation, translation = self._lookup_map_transform(msg)
            if rotation is not None:
                intrinsics = np.asarray(camera_info.k).reshape(3, 3)
                instances = []
                for mask, box, cls, confidence, track in zip(
                    masks, xyxy, classes, confs, track_ids
                ):
                    if int(cls) != 0:
                        continue
                    points = instance_points(
                        depth,
                        mask,
                        intrinsics,
                        rotation,
                        translation,
                        stride=self.projection_stride,
                        min_depth=self.min_depth_m,
                        max_depth=self.max_depth_m,
                        bbox=box,
                    )
                    instances.append((points, int(cls), float(confidence), int(track)))
                header = Header(stamp=msg.header.stamp, frame_id=self.fixed_frame)
                center = self.grid_geometry.snap_center(*translation[:2])
                self.person_markers_pub.publish(
                    person_markers(header, instances, self.grid_geometry, center)
                )
        with self._condition:
            publish_debug = self._publish_debug
        if publish_debug and self.debug_pub.get_subscription_count():
            self._publish_debug_image(
                msg, self._as_bgr(image, encoding), names, xyxy, classes, confs, track_ids, masks
            )
        self._processed += 1
        self._infer_times.append(elapsed_ms)
        age = self._message_age_ms(msg)
        if age is not None:
            self._ages.append(age)

    def _handle_result(self, msg, depth, camera_info, image, image_encoding, result, elapsed_ms):
        boxes_started = time.perf_counter()
        boxes = result.boxes
        if boxes is None:
            xyxy = np.empty((0, 4), dtype=np.float32)
            classes = np.empty(0, dtype=np.int32)
            confs = np.empty(0, dtype=np.float32)
            track_ids = np.empty(0, dtype=np.int32)
        else:
            # Boxes 的 xyxy/cls/conf/id 都是同一个 CUDA tensor 的视图。逐属性
            # .cpu() 会触发多次 GPU->CPU 同步；一次搬完整行后在 CPU 上切列。
            box_data = boxes.data.detach().cpu().numpy()
            xyxy = box_data[:, :4].astype(np.float32, copy=True)
            if boxes.is_track:
                track_ids = box_data[:, 4].astype(np.int32, copy=True)
                confs = box_data[:, 5].astype(np.float32, copy=True)
                classes = box_data[:, 6].astype(np.int32, copy=True)
            else:
                track_ids = np.full(len(box_data), -1, dtype=np.int32)
                confs = box_data[:, 4].astype(np.float32, copy=True)
                classes = box_data[:, 5].astype(np.int32, copy=True)
        self._box_times.append((time.perf_counter() - boxes_started) * 1000.0)

        # 掩膜还原。GPU 路径批量缩放后 D2H；CPU 路径先 D2H 原掩膜
        # 再逐实例 cv2.resize。以机器人现场 A/B 测量选择路径。
        _t_rs0 = time.perf_counter()
        with self._condition:
            need_instance_geometry = (
                self.separate_dynamic_obstacles
                or (
                    self.person_markers_pub is not None
                    and self.person_markers_pub.get_subscription_count() > 0
                )
                or (
                    self._publish_tracked_obstacles
                    and self.tracked_obstacles_pub.get_subscription_count() > 0
                )
                or (
                    self._publish_obstacle_markers
                    and self.obstacle_markers_pub.get_subscription_count() > 0
                )
            )
            want_masks = need_instance_geometry or (
                self._publish_debug and self.debug_pub.get_subscription_count() > 0
            )
        need_masks = want_masks and result.masks is not None
        if not need_masks:
            masks = np.empty((0, *depth.shape), dtype=bool)
        elif self.gpu_preprocess:
            # 当前模型输入和掩膜都在 GPU。这里直接批量还原，再一次 D2H；避免
            # 先把原始掩膜搬到 CPU 后逐实例 cv2.resize。旧离线基准的交叉点约
            # N=7，但现场共享 GPU/CPU 负载下，常态 N=2-4 的 CPU 路径也要
            # 7-10ms，因此以现场完整 worker 周期为准统一走 GPU。
            masks = resize_masks_gpu(result.masks.data.detach(), depth.shape).cpu().numpy()
        else:
            masks = resize_masks(result.masks.data.detach().cpu().numpy(), depth.shape)
        self._resize_mask_times.append((time.perf_counter() - _t_rs0) * 1000.0)
        self._mask_counts.append(len(masks))
        count = min(len(xyxy), len(masks)) if want_masks else len(xyxy)
        if want_masks and (count != len(xyxy) or count != len(masks)):
            self.get_logger().warning(
                f"YOLO boxes/masks 数量不一致: boxes={len(xyxy)} masks={len(masks)}"
            )
        xyxy = xyxy[:count]
        classes = classes[:count]
        confs = confs[:count]
        track_ids = track_ids[:count]
        masks = masks[:count]
        if not self.geometry_mapping_enabled:
            self._handle_semantic_outputs(
                msg,
                depth,
                camera_info,
                image,
                image_encoding,
                result.names,
                xyxy,
                classes,
                confs,
                track_ids,
                masks,
                elapsed_ms,
            )
            return
        tf_started = time.perf_counter()
        rotation, translation = self._lookup_map_transform(msg)
        _, robot_center = self._lookup_map_transform(msg, source_frame="base_link")
        self._tf_times.append((time.perf_counter() - tf_started) * 1000.0)
        if rotation is None or robot_center is None:
            return  # Latest TF is not available yet; skip without inventing a transform.
        world_body_pose = None
        if self.fixed_frame in ("body_zup", "base_link"):
            history_frame = "map" if self.fixed_frame == "base_link" else "camera_init"
            try:
                tf = self.tf_buffer.lookup_transform(
                    history_frame,
                    self.fixed_frame,
                    rclpy.time.Time(),
                    timeout=Duration(seconds=0.0),
                )
                if self.fixed_frame == "base_link":
                    age = (
                        self.get_clock().now().nanoseconds
                        - rclpy.time.Time.from_msg(tf.header.stamp).nanoseconds
                    ) / 1e9
                    if not -0.1 <= age <= 2.0:
                        raise ValueError(f"map TF age {age:.3f}s")
                q = tf.transform.rotation
                wr = quaternion_matrix(q.x, q.y, q.z, q.w)
                wt = np.asarray(
                    [
                        tf.transform.translation.x,
                        tf.transform.translation.y,
                        tf.transform.translation.z,
                    ],
                    dtype=np.float64,
                )
                if (
                    not np.isfinite(wr).all()
                    or not np.isfinite(wt).all()
                    or not np.allclose(wr[2], (0.0, 0.0, 1.0), atol=1e-5)
                    or not np.allclose(wr[:, 2], (0.0, 0.0, 1.0), atol=1e-5)
                ):
                    raise ValueError(
                        f"{history_frame} -> {self.fixed_frame} is not gravity-aligned; "
                        "height-map history requires yaw-only rotation"
                    )
                world_body_pose = wr, wt
            except (tf2_ros.TransformException, ValueError) as exc:
                self.get_logger().warning(
                    f"{self.fixed_frame} 历史变换不可用，本帧重建: {exc}", throttle_duration_sec=5.0
                )
                if self.fixed_frame == "body_zup":
                    return
        with self._condition:
            publish_semantic_points = self._publish_semantic_points
        points_in_map = []
        K = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
        if rotation is not None and need_instance_geometry:
            instance_started = time.perf_counter()
            points_in_map = [
                instance_points(
                    depth,
                    mask,
                    K,
                    rotation,
                    translation,
                    stride=self.projection_stride,
                    min_depth=self.min_depth_m,
                    max_depth=self.max_depth_m,
                    bbox=box,
                )
                for mask, box in zip(masks, xyxy)
            ]
            self._instance_times.append((time.perf_counter() - instance_started) * 1000.0)
        self._projected_instances = getattr(self, "_projected_instances", 0) + sum(
            bool(len(points)) for points in points_in_map
        )
        if rotation is not None:
            stamp_sec = stamp_ns(msg.header) / 1e9
            # Camera rotation relative to body_zup omits body yaw. Use the stable
            # odometry frame for motion confidence, including robot/head motion.
            motion_rotation = (
                world_body_pose[0] @ rotation if world_body_pose is not None else rotation
            )
            angular_rate = self._angular_rate(motion_rotation, stamp_sec)
            confidence = self._confidence_from_angular_rate(angular_rate)
            dynamic_instances = []
            for cls, track_id, conf, points in zip(classes, track_ids, confs, points_in_map):
                if int(cls) in self.dynamic_classes:
                    self.dynamic_layer.update(int(track_id), points, stamp_sec)
                    dynamic_instances.append((points, int(cls), float(conf), int(track_id)))

            scene_started = time.perf_counter()
            _t0 = scene_started
            dynamic_exclusion = None
            if self.separate_dynamic_obstacles:
                dynamic_exclusion = dynamic_exclusion_mask(
                    masks,
                    classes,
                    self.dynamic_classes,
                    dilate_px=self.dynamic_exclusion_dilate_px,
                )
            _t1 = time.perf_counter()
            want_mask_diag = (
                self.separate_dynamic_obstacles
                and self._publish_mask_diagnostic
                and self.mask_diagnostic_pub.get_subscription_count() > 0
            )
            dynamic_labels = None
            if want_mask_diag:
                _, dynamic_labels = dynamic_label_image(
                    masks,
                    classes,
                    confs,
                    self.dynamic_classes,
                    dilate_px=self.dynamic_exclusion_dilate_px,
                )
            scene_result = scene_points(
                depth,
                K,
                rotation,
                translation,
                stride=self.scene_projection_stride,
                min_depth=self.min_depth_m,
                max_depth=self.max_depth_m,
                exclude_mask=dynamic_exclusion,
                return_pixels=want_mask_diag,
                # FFS dense depth already passed the native isolated-edge filter.
                # Avoid a second gradient rejection pass during scene projection.
                edge_thresh=0.0,
                robot_center=robot_center,
            )
            if want_mask_diag:
                scene_in_map, scene_pixels = scene_result
            else:
                scene_in_map = scene_result
                scene_pixels = None
            _t2 = time.perf_counter()
            camera_origin = translation[:2]
            if world_body_pose is None:
                if self.fixed_frame == "base_link":
                    self.elevation_fusion.reset(camera_origin)
                    self._body_map_pose = None
                else:
                    self.elevation_fusion.move(camera_origin)
            else:
                previous = self._body_map_pose
                wr, wt = world_body_pose
                if (
                    previous is None
                    or stamp_sec <= previous[2]
                    or stamp_sec - previous[2] > max(self.elevation_ttl_sec, 1.0)
                ):
                    self.elevation_fusion.reset(camera_origin)
                else:
                    old_r, old_t, _ = previous
                    self.elevation_fusion.reframe(camera_origin, wr.T @ old_r, wr.T @ (old_t - wt))
                self._body_map_pose = (wr.copy(), wt.copy(), stamp_sec)
            _t3 = time.perf_counter()
            # Crop before estimating terrain so points outside the rolling map
            # cannot move its ground reference. Use the snapped map geometry.
            gi, gj = self.grid_geometry.world_to_grid(
                scene_in_map[:, 0], scene_in_map[:, 1], self.elevation_fusion.center
            )
            n = self.grid_geometry.size
            inside = (gi >= 0) & (gi < n) & (gj >= 0) & (gj < n)
            scene_in_map = scene_in_map[inside]
            if scene_pixels is not None:
                scene_pixels = scene_pixels[inside]
            ground_model = None
            ground_z = None
            if self.ground_model_mode == "patchwork":
                ground_model = self.patchwork_ground.estimate(
                    scene_in_map,
                    self.grid_geometry,
                    self.elevation_fusion.center,
                    translation,
                    self.ground_config,
                )
                self._ground_observed_fraction = float((ground_model.confidence >= 1.0).mean())
            elif self.ground_model_mode == "local":
                ground_model = estimate_local_ground(
                    scene_in_map,
                    self.grid_geometry,
                    self.elevation_fusion.center,
                    robot_center[:2],
                    self.ground_config,
                )
                self._ground_observed_fraction = float((ground_model.confidence >= 1.0).mean())
            else:
                raw_ground_z = estimate_ground_z(scene_in_map)
                gz_window = int(self.get_parameter("ground_z_median_window").value)
                ground_z = self.elevation_fusion.smooth_ground_z(raw_ground_z, window=gz_window)
            _t4 = time.perf_counter()
            # CUDA fusion clips points and classifies cell tops itself. Per-point
            # classes are only needed for the optional semantic point cloud.
            cuda_scene = (
                self.ground_model_mode == "patchwork"
                and not self.separate_dynamic_obstacles
                and not publish_semantic_points
            )
            if cuda_scene:
                static_scene_points = scene_in_map
                scene_obstacle = np.empty(0, dtype=bool)
            else:
                static_scene_points, ground_z, scene_obstacle, _ = prepare_scene_points(
                    scene_in_map,
                    ground_z=ground_z,
                    obstacle_height=self.elevation_fusion.obstacle_height,
                    max_height_above_ground=self.max_static_height_above_ground_m,
                    ground_model=ground_model,
                )
            # 高程要不要含 person: 含了机器人才知道人占了多高的空间，但 person
            # 不参与 semantic/freespace 计分(由 ElevationFusion 按点分流)。
            _t5 = time.perf_counter()
            fusion_points, fusion_dynamic = static_scene_points, None
            if (
                self.separate_dynamic_obstacles
                and self.elevation_include_dynamic
                and dynamic_instances
            ):
                person_points = [instance[0] for instance in dynamic_instances if len(instance[0])]
                if person_points:
                    person_stack = np.vstack(person_points)
                    fusion_points = np.vstack((static_scene_points, person_stack))
                    fusion_dynamic = np.concatenate(
                        (
                            np.zeros(len(static_scene_points), dtype=bool),
                            np.ones(len(person_stack), dtype=bool),
                        )
                    )
            _t6 = time.perf_counter()
            self.elevation_fusion.decay()
            # 先清除超过 TTL 未再被观测的格子，再写入本帧观测，
            # 这样本帧看到的格子会以完整权重重新建立。
            self.elevation_fusion.expire(stamp_sec, ttl_sec=self.elevation_ttl_sec)
            if len(fusion_points) or ground_model is not None:
                self.elevation_fusion.update(
                    fusion_points,
                    ground_z=ground_z,
                    stamp_sec=stamp_sec,
                    dynamic=fusion_dynamic,
                    confidence=confidence,
                    ground_model=ground_model,
                    max_height_above_ground=(
                        self.max_static_height_above_ground_m if cuda_scene else None
                    ),
                )
            _t7 = time.perf_counter()
            if self.ground_model_mode == "patchwork":
                self._last_ground_profile = dict(
                    ground_geometry_backend=self.patchwork_ground.geometry_backend,
                    native_ground_ms=ground_model.native_ms,
                    ground_adapter_ms=ground_model.total_ms,
                    ground_stage_ms=(_t4 - _t3) * 1000,
                    projection_ms=(_t2 - _t1) * 1000,
                    map_move_ms=(_t3 - _t2) * 1000,
                    prepare_ms=(_t5 - _t4) * 1000,
                    fusion_ms=(_t7 - _t6) * 1000,
                    scene_ms=(_t7 - scene_started) * 1000,
                    ground_labels=ground_model.label_counts,
                    map_free_cells=int((ground_model.state == 0).sum()),
                    map_blocked_cells=int((ground_model.state == 1).sum()),
                    map_unknown_cells=int((ground_model.state < 0).sum()),
                    ground_observed_fraction=self._ground_observed_fraction,
                )
            self._scene_times.append((_t7 - scene_started) * 1000.0)
            self._scene_stage_times.append(
                (
                    (_t1 - _t0) * 1000,
                    (_t2 - _t1) * 1000,
                    (_t3 - _t2) * 1000,
                    (_t4 - _t3) * 1000,
                    (_t5 - _t4) * 1000,
                    (_t6 - _t5) * 1000,
                    (_t7 - _t6) * 1000,
                )
            )
            self._scene_point_counts.append(
                self.elevation_fusion._cuda.last_point_count
                if cuda_scene
                else len(static_scene_points)
            )
            snapshot_started = time.perf_counter()
            map_snapshot = build_map_snapshot(
                self.elevation_fusion,
                self.dynamic_layer if self.separate_dynamic_obstacles else None,
                stamp_sec,
                include_ground=self.publish_ground_layers,
            )
            self._snapshot_times.append((time.perf_counter() - snapshot_started) * 1000.0)
            if self._last_ground_profile is not None:
                self._last_ground_profile.update(
                    snapshot_ms=self._snapshot_times[-1],
                    fusion_backend="cuda",
                )
        else:
            dynamic_instances = []
            static_scene_points = np.empty((0, 3), np.float32)
            scene_obstacle = np.empty(0, dtype=bool)
            map_snapshot = None
            # 无 TF 时静态链路整个跳过, 诊断图仍需这些名字存在
            want_mask_diag = False
            scene_pixels = np.empty((0, 2), np.int32)

        if (
            publish_semantic_points
            and rotation is not None
            and self.semantic_points_pub.get_subscription_count() > 0
        ):
            points_started = time.perf_counter()
            points_header = Header()
            points_header.stamp = msg.header.stamp
            points_header.frame_id = self.fixed_frame
            semantic_instances = dynamic_instances if self.separate_dynamic_obstacles else []
            cloud = build_semantic_point_cloud(
                points_header,
                [instance[0] for instance in semantic_instances],
                [instance[1] for instance in semantic_instances],
                [instance[2] for instance in semantic_instances],
                [instance[3] for instance in semantic_instances],
                self.dynamic_classes,
                self.semantic_points_max_points,
                scene_points=static_scene_points,
                scene_obstacle=scene_obstacle,
                scene_state=(
                    ground_model.classify(
                        static_scene_points, self.elevation_fusion.obstacle_height
                    )
                    if ground_model is not None
                    else None
                ),
            )
            self.semantic_points_pub.publish(cloud)
            self._points_times.append((time.perf_counter() - points_started) * 1000.0)
        self.latest_result = {
            "header": msg.header,
            "depth": depth,
            "camera_matrix": np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3),
            "masks": masks,
            "points_in_map": points_in_map,
            "map_snapshot": map_snapshot,
            "xyxy": xyxy,
            "classes": classes,
            "confidences": confs,
            "track_ids": track_ids,
        }

        with self._condition:
            publish_grid_map = self._publish_grid_map
        if (
            map_snapshot is not None
            and publish_grid_map
            and self.grid_map_pub.get_subscription_count() > 0
        ):
            grid_started = time.perf_counter()
            grid_header = Header()
            grid_header.stamp = msg.header.stamp
            grid_header.frame_id = self.fixed_frame
            self.grid_map_pub.publish(
                build_grid_map_message(
                    grid_header,
                    self.grid_geometry,
                    map_snapshot,
                )
            )
            self._grid_map_times.append((time.perf_counter() - grid_started) * 1000.0)
            if self._last_ground_profile is not None:
                self._last_ground_profile["grid_message_publish_ms"] = self._grid_map_times[-1]

        if map_snapshot is not None and self._publish_planar_outputs:
            planar_started = time.perf_counter()
            planar_header = Header()
            planar_header.stamp = msg.header.stamp
            planar_header.frame_id = self.fixed_frame
            if self.occupancy_pub.get_subscription_count() > 0:
                self.occupancy_pub.publish(
                    occupancy_message(planar_header, self.grid_geometry, map_snapshot)
                )
            if self.person_markers_pub.get_subscription_count() > 0:
                self.person_markers_pub.publish(
                    person_markers(
                        planar_header, dynamic_instances, self.grid_geometry, map_snapshot["center"]
                    )
                )
            if self._last_ground_profile is not None:
                self._last_ground_profile["planar_message_publish_ms"] = (
                    time.perf_counter() - planar_started
                ) * 1000.0

        with self._condition:
            publish_tracked_obstacles = self._publish_tracked_obstacles
        # 本帧的障碍列表, 供 marker 复用避免重复计算
        self._latest_obstacles = None
        if (
            publish_tracked_obstacles
            and rotation is not None
            and self.tracked_obstacles_pub.get_subscription_count() > 0
        ):
            obstacle_started = time.perf_counter()
            # 必须显式 expire: 轨迹过期只发生在 DynamicLayer.rasterize() 内,
            # 而 rasterize 仅在 publish_grid_map 开启时才被调用。不在这里做,
            # 关掉 GridMap 时会把已消失的目标一直当成障碍发出去。
            self.dynamic_layer.expire(stamp_sec)
            obstacles = collect_obstacles(
                self.dynamic_layer,
                stamp_sec,
                window_sec=self.velocity_window_sec,
            )
            # 本帧的 class_id / confidence 只存在于 dynamic_instances,
            # DynamicLayer 里没有, 按 track_id 建索引带过去。
            meta = {
                int(track_id): (int(cls), float(conf))
                for _, cls, conf, track_id in dynamic_instances
            }
            self.tracked_obstacles_pub.publish(
                self._build_tracked_obstacle_message(msg.header, obstacles, meta)
            )
            self._obstacle_times.append((time.perf_counter() - obstacle_started) * 1000.0)
            self._obstacle_counts.append(len(obstacles))
            self._latest_obstacles = obstacles

        with self._condition:
            publish_markers = self._publish_obstacle_markers
        if (
            publish_markers
            and rotation is not None
            and self.obstacle_markers_pub.get_subscription_count() > 0
        ):
            # 障碍列表可能尚未在本帧算过(自定义消息无订阅者时), 补算一次
            marker_obstacles = self._latest_obstacles
            if marker_obstacles is None:
                self.dynamic_layer.expire(stamp_sec)
                marker_obstacles = collect_obstacles(
                    self.dynamic_layer,
                    stamp_sec,
                    window_sec=self.velocity_window_sec,
                )
            self.obstacle_markers_pub.publish(
                build_obstacle_markers(
                    marker_obstacles,
                    msg.header,
                    self.fixed_frame,
                    lifetime_sec=self.obstacle_marker_lifetime_sec,
                )
            )

        with self._condition:
            publish_debug = self._publish_debug
        if publish_debug and self.debug_pub.get_subscription_count() > 0:
            self._publish_debug_image(
                msg,
                self._as_bgr(image, image_encoding),
                result.names,
                xyxy,
                classes,
                confs,
                track_ids,
                masks,
            )
        if want_mask_diag:
            self._publish_mask_diagnostic_image(
                msg,
                self._as_bgr(image, image_encoding),
                masks,
                classes,
                dynamic_labels,
                scene_pixels,
            )

        self._processed += 1
        self._infer_times.append(elapsed_ms)
        age_ms = self._message_age_ms(msg)
        if age_ms is not None:
            self._ages.append(age_ms)

    def _build_tracked_obstacle_message(self, source_header, obstacles, meta):
        """把障碍估计装配成 TrackedObstacleArray。

        header.stamp 沿用图像采集时刻而非发布时刻, 使用方据此判断数据新鲜度。
        """
        array = TrackedObstacleArray()
        array.header.stamp = source_header.stamp
        array.header.frame_id = self.fixed_frame
        for item in obstacles:
            obstacle = TrackedObstacle()
            obstacle.track_id = item["track_id"]
            # 轨迹可能在本帧未被更新(仍在 TTL 内), 此时没有当帧 class/conf
            class_id, confidence = meta.get(item["track_id"], (-1, 0.0))
            obstacle.class_id = class_id
            obstacle.confidence = confidence
            obstacle.centroid.x, obstacle.centroid.y, obstacle.centroid.z = item["centroid"]
            obstacle.size.x, obstacle.size.y, obstacle.size.z = item["size"]
            obstacle.velocity.x, obstacle.velocity.y, obstacle.velocity.z = item["velocity"]
            obstacle.velocity_valid = item["velocity_valid"]
            obstacle.velocity_window_sec = item["velocity_window_sec"]
            obstacle.observation_count = item["observation_count"]
            obstacle.track_age_sec = item["track_age_sec"]
            obstacle.point_count = item["point_count"]
            array.obstacles.append(obstacle)
        return array

    def _lookup_map_transform(self, msg, source_frame=None):
        source_frame = source_frame or msg.header.frame_id
        stamp = rclpy.time.Time()  # User-selected latest-TF approximation.
        try:
            tf = self.tf_buffer.lookup_transform(
                self.fixed_frame,
                source_frame,
                stamp,
                timeout=Duration(seconds=0.0),
            )
        except tf2_ros.TransformException as exc:
            self.get_logger().warning(
                f"拒绝语义投影: {self.fixed_frame}<-{source_frame} " f"无可用的最新TF: {exc}",
                throttle_duration_sec=5.0,
            )
            return None, None
        now = time.monotonic()
        if now - self._latest_tf_report >= 10.0:
            self._latest_tf_report = now
            age_ms = (
                self.get_clock().now().nanoseconds
                - rclpy.time.Time.from_msg(tf.header.stamp).nanoseconds
            ) / 1e6
            self.get_logger().info(
                f"Latest TF {self.fixed_frame}<-{source_frame} age={age_ms:.1f}ms; "
                "projection is approximate, not image-time synchronized"
            )
        q = tf.transform.rotation
        rotation = quaternion_matrix(q.x, q.y, q.z, q.w)
        t = tf.transform.translation
        translation = np.asarray([t.x, t.y, t.z], dtype=np.float64)
        return rotation, translation

    def _angular_rate(self, rotation, stamp_sec):
        """帧间角速度(围绕任意轴的总转动速率, rad/s), 由本帧跟上一帧的
        map<-相机 旋转矩阵算相对旋转角、除以时间差得到——数据本来就有
        (每帧都要查 _lookup_map_transform), 不用额外订阅任何速度话题。
        首帧或时间差过小时返回0(冷启动/异常, 不当作旋转)。"""
        prev = self._prev_pose_for_rate
        self._prev_pose_for_rate = (stamp_sec, rotation)
        if prev is None:
            return 0.0
        prev_stamp, prev_rotation = prev
        dt = stamp_sec - prev_stamp
        if dt <= 1e-3:
            return 0.0
        r_delta = rotation @ prev_rotation.T
        cos_angle = float(np.clip((np.trace(r_delta) - 1.0) / 2.0, -1.0, 1.0))
        return math.acos(cos_angle) / dt

    def _confidence_from_angular_rate(self, angular_rate):
        """角速度->置信度权重(0~1)的分段线性映射, 见 declare_parameter 里
        full_trust/zero_trust/min_confidence_weight 的说明。"""
        full_trust = float(self.get_parameter("full_trust_angular_rate").value)
        zero_trust = float(self.get_parameter("zero_trust_angular_rate").value)
        min_weight = float(self.get_parameter("min_confidence_weight").value)
        if angular_rate <= full_trust:
            return 1.0
        if angular_rate >= zero_trust or zero_trust <= full_trust:
            return min_weight
        frac = (angular_rate - full_trust) / (zero_trust - full_trust)
        return 1.0 - frac * (1.0 - min_weight)

    def _message_age_ms(self, msg):
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        if stamp_ns <= 0:
            return None
        age_ms = (self.get_clock().now().nanoseconds - stamp_ns) / 1e6
        if age_ms < 0.0 or age_ms > 60_000.0:
            return None
        return age_ms

    def _log_performance(self):
        recent = np.asarray(list(self._infer_times)[-20:], dtype=np.float64)
        if recent.size == 0:
            return  # No successfully projected frame yet (e.g. waiting for TF).
        age_text = "n/a"
        if self._ages:
            recent_ages = np.asarray(list(self._ages)[-20:], dtype=np.float64)
            age_text = f"{recent_ages.mean():.1f}ms"
        post_text = "n/a"
        if self._post_times:
            recent_post = np.asarray(list(self._post_times)[-20:], dtype=np.float64)
            post_text = f"{recent_post.mean():.1f}ms"
        points_text = "off"
        if self._points_times:
            recent_points = np.asarray(list(self._points_times)[-20:], dtype=np.float64)
            points_text = f"{recent_points.mean():.1f}ms"
        scene_text = "off"
        if self._scene_times:
            recent_scene = np.asarray(list(self._scene_times)[-20:], dtype=np.float64)
            recent_counts = np.asarray(list(self._scene_point_counts)[-20:], dtype=np.float64)
            scene_text = f"{recent_scene.mean():.1f}ms/{recent_counts.mean():.0f}pts"
            if self._scene_stage_times:
                _st = np.asarray(list(self._scene_stage_times)[-20:], dtype=np.float64).mean(axis=0)
                scene_text += (
                    "[dynlbl=%.1f/scnpts=%.1f/move=%.1f/gz=%.1f/"
                    "prep=%.1f/person=%.1f/fusion=%.1f]" % tuple(_st)
                )
        grid_map_text = "off"
        if self._grid_map_times:
            recent_grid_map = np.asarray(list(self._grid_map_times)[-20:], dtype=np.float64)
            grid_map_text = f"{recent_grid_map.mean():.1f}ms"
        obstacle_text = "off"
        if self._obstacle_times:
            recent_obstacle = np.asarray(list(self._obstacle_times)[-20:], dtype=np.float64)
            recent_obstacle_counts = np.asarray(list(self._obstacle_counts)[-20:], dtype=np.float64)
            obstacle_text = (
                f"{recent_obstacle.mean():.1f}ms/" f"{recent_obstacle_counts.mean():.1f}obj"
            )
        track_text = "n/a"
        if self._speed_pre:
            pre_m = np.asarray(list(self._speed_pre)[-20:], dtype=np.float64).mean()
            infer_m = np.asarray(list(self._speed_infer)[-20:], dtype=np.float64).mean()
            post_m = np.asarray(list(self._speed_post)[-20:], dtype=np.float64).mean()
            tracker_m = np.asarray(
                list(self._track_unattributed_times)[-20:], dtype=np.float64
            ).mean()
            track_text = (
                f"pre={pre_m:.1f}/infer={infer_m:.1f}/"
                f"nms_mask={post_m:.1f}/unattributed={tracker_m:.1f}"
            )
        resize_text = "n/a"
        if self._resize_mask_times:
            _rm = np.asarray(list(self._resize_mask_times)[-20:], dtype=np.float64).mean()
            _mc = np.asarray(list(self._mask_counts)[-20:], dtype=np.float64).mean()
            resize_text = f"{_rm:.2f}ms/{_mc:.1f}masks"
        depth_wait_text = "n/a"
        if self._depth_wait_times:
            recent_depth_wait = np.asarray(list(self._depth_wait_times)[-20:], dtype=np.float64)
            depth_wait_text = f"{recent_depth_wait.mean():.1f}ms"
        queue_delay_text = "n/a"
        if self._queue_delays:
            recent_queue = np.asarray(list(self._queue_delays)[-20:], dtype=np.float64)
            queue_delay_text = f"{recent_queue.mean():.1f}ms"
        recv_delay_text = "n/a"
        if self._recv_delays:
            recent_recv = np.asarray(list(self._recv_delays)[-20:], dtype=np.float64)
            recv_delay_text = f"{recent_recv.mean():.1f}ms"
        worker_text = "n/a"
        capacity_hz = 0.0
        if self._worker_times:
            recent_worker = np.asarray(list(self._worker_times)[-20:], dtype=np.float64)
            worker_text = f"{recent_worker.mean():.1f}ms"
            capacity_hz = 1000.0 / recent_worker.mean()
        post_stage_text = "n/a"
        if self._box_times:

            def _mean(values):
                if not values:
                    return float("nan")
                return np.asarray(list(values)[-20:], dtype=np.float64).mean()

            post_stage_text = (
                f"box={_mean(self._box_times):.1f}/"
                f"mask={_mean(self._resize_mask_times):.1f}/"
                f"tf={_mean(self._tf_times):.1f}/"
                f"instance={_mean(self._instance_times):.1f}/"
                f"snapshot={_mean(self._snapshot_times):.1f}"
            )
        self.get_logger().info(
            f"YOLO性能: processed={self._processed} received={self._received} "
            f"dropped={self._dropped} mean={recent.mean():.1f}ms "
            f"p50={np.percentile(recent, 50):.1f}ms "
            f"p95={np.percentile(recent, 95):.1f}ms "
            f"capacity={capacity_hz:.2f}Hz worker={worker_text} track[{track_text}]ms "
            f"post={post_text}[{post_stage_text}] age={age_text} depth_wait={depth_wait_text} "
            f"depth_timeouts={self._depth_timeouts} "
            f"recv_delay={recv_delay_text} queue_delay={queue_delay_text} "
            f"resize_masks={resize_text} "
            f"semantic_points={points_text} scene={scene_text} grid_map={grid_map_text} "
            f"ground={self.ground_model_mode}/observed={getattr(self, '_ground_observed_fraction', 0.0):.1%} "
            f"obstacles={obstacle_text} "
            f"projected_instances={getattr(self, '_projected_instances', 0)} "
            f"debug={self._publish_debug}"
        )

    def _publish_mask_diagnostic_image(
        self, msg, image, masks, classes, dynamic_labels, scene_pixels
    ):
        """发布掩膜诊断图: 每层排除各用一种纯色, 便于定位掩膜缺口。

        绿=原始 YOLO 掩膜, 黄=膨胀补的一圈, 青=仍然进入静态层的像素。
        人身上出现青色即为泄漏(掩膜没盖住的部分被当成了静态障碍)。
        """
        shape = image.shape[:2]
        core = np.zeros(shape, dtype=bool)
        if masks is not None and len(masks):
            for mask, cls in zip(masks, classes):
                if int(cls) in self.dynamic_classes:
                    core |= mask
        wide = np.asarray(dynamic_labels) >= 0

        static = np.zeros(shape, dtype=bool)
        if scene_pixels is not None and len(scene_pixels):
            static[scene_pixels[:, 0], scene_pixels[:, 1]] = True

        view = build_mask_diagnostic(image, core, wide, static_mask=static)
        cv2.putText(
            view,
            "green=mask  yellow=dilate  cyan=static(leak)",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out = Image()
        out.header = msg.header
        out.height, out.width = view.shape[:2]
        out.encoding = "bgr8"
        out.is_bigendian = False
        out.step = out.width * 3
        payload = byte_array("B")
        payload.frombytes(view.tobytes())
        out.data = payload
        self.mask_diagnostic_pub.publish(out)

    def _publish_debug_image(self, msg, image, names, xyxy, classes, confs, track_ids, masks):
        view = image.copy()
        if masks is not None:
            for index, mask in enumerate(masks):
                color = _COLORS[index % len(_COLORS)]
                view[mask] = (0.55 * view[mask] + 0.45 * color).astype(np.uint8)

        for (x1, y1, x2, y2), cls, score, track_id in zip(
            xyxy.astype(np.int32), classes, confs, track_ids
        ):
            color = tuple(int(x) for x in _COLORS[max(track_id, 0) % len(_COLORS)])
            label = f"{names.get(int(cls), str(cls))} id={track_id} {score:.2f}"
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                view,
                label,
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            view,
            f"YOLO26n-seg TensorRT  frame={self._processed}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out = Image()
        out.header = msg.header
        out.height, out.width = view.shape[:2]
        out.encoding = "bgr8"
        out.is_bigendian = False
        out.step = out.width * 3
        payload = byte_array("B")
        payload.frombytes(view.tobytes())
        out.data = payload
        self.debug_pub.publish(out)

    def destroy_node(self):
        with self._condition:
            self._stopping = True
            self._latest_image = None
            self._depth_by_stamp.clear()
            self._condition.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=10.0)
        self.tf_listener.unregister()
        self.tf_listener.executor.shutdown(timeout_sec=2.0)
        self.tf_listener.dedicated_listener_thread.join(timeout=2.0)
        self._tf_node.destroy_node()
        return super().destroy_node()


def main(args=None):
    from rclpy.signals import SignalHandlerOptions
    import signal

    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        raise KeyboardInterrupt

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)

    # Keep the context valid until the inference and TF threads have joined.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = YoloSegNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if not stop_requested:
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
