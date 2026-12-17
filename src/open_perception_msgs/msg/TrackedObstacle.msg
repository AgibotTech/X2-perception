# 单个被跟踪的动态障碍物。位置与速度均在 header.frame_id 坐标系下(通常为 map)。
#
# 注意: 质心由可见表面点云求得, 因此偏向相机一侧, 不是物体几何中心。
# 单目视角下无法观测背面, 这个偏差无法消除, 使用方需自行留余量。

# BoT-SORT 分配的跟踪 ID。同一物体在连续观测中保持不变;
# 目标丢失并重新出现时会得到新 ID(无 ReID)。ID 可能被回收复用。
int32 track_id

# COCO 类别号(0 = person)。
int32 class_id

# 检测置信度 [0, 1]。
float32 confidence

# 可见点云质心。
geometry_msgs/Point centroid

# 轴对齐包围盒尺寸(米)。由可见点云范围求得, 会低估被遮挡的方向。
geometry_msgs/Vector3 size

# 水平速度(米/秒)。由质心在时间窗内的位移估计;
# 观测不足时为 0 并将 velocity_valid 置 false。
geometry_msgs/Vector3 velocity

# 速度是否可用。样本不足或时间跨度过短时为 false。
bool velocity_valid

# 速度估计所用的时间跨度(秒)。0 表示速度无效。
float32 velocity_window_sec

# 参与本次估计的观测帧数。
uint16 observation_count

# 该轨迹被首次观测至今的时长(秒)。可用于判断轨迹成熟度。
float32 track_age_sec

# 本帧该目标的点数。
uint32 point_count
