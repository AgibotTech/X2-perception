# 某一时刻的全部动态障碍物。
#
# header.stamp 为触发本次检测的图像采集时刻(非发布时刻),
# header.frame_id 为障碍物位姿所在坐标系(通常为 map)。
std_msgs/Header header
TrackedObstacle[] obstacles
