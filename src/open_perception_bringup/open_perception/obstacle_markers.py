"""把动态障碍估计画成 visualization_msgs/MarkerArray。

Foxglove 3D 面板与 RViz 都原生渲染 MarkerArray, 自定义消息则不会被画出来,
所以可视化走这条路; 机器可读的速度/ID 仍由 TrackedObstacleArray 承载。
"""

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

MARKERS_TOPIC = "/open_perception/debug/obstacle_markers"

NS_BOX = "obstacle_box"
NS_VELOCITY = "obstacle_velocity"
NS_LABEL = "obstacle_label"

# scale 为 0 的 marker 不会被渲染。单点点簇某一维范围恰好是 0,
# 因此必须有下限。
MIN_BOX_EXTENT_M = 0.05
# marker 存活时长。发布中断时让它自然消失, 而不是永久留在画面上。
DEFAULT_LIFETIME_SEC = 0.5
# 箭头表示"按当前速度 1 秒后到哪", 便于直观判断朝向与快慢。
VELOCITY_ARROW_SEC = 1.0
# 速度过小时箭头退化成一个点, 不画。
MIN_ARROW_SPEED = 0.1


def _duration(seconds):
    out = Duration()
    out.sec = int(seconds)
    out.nanosec = int((seconds - int(seconds)) * 1e9)
    return out


def _base(header, frame_id, namespace, marker_id, lifetime_sec):
    marker = Marker()
    marker.header.stamp = header.stamp
    marker.header.frame_id = frame_id
    marker.ns = namespace
    marker.id = int(marker_id)
    marker.action = Marker.ADD
    marker.lifetime = _duration(lifetime_sec)
    marker.pose.orientation.w = 1.0
    return marker


def build_obstacle_markers(obstacles, header, frame_id, lifetime_sec=DEFAULT_LIFETIME_SEC):
    """产出一帧 MarkerArray。

    首个 marker 是 DELETEALL: 上一帧存在、本帧消失的目标必须被显式删除,
    否则 Foxglove 会把它的 marker 一直留在画面上(经典 MarkerArray 残影)。
    """
    array = MarkerArray()

    clear = Marker()
    clear.header.stamp = header.stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    array.markers.append(clear)

    for item in obstacles:
        track_id = int(item["track_id"])
        cx, cy, cz = item["centroid"]
        sx, sy, sz = item["size"]
        vx, vy, _ = item["velocity"]
        valid = bool(item["velocity_valid"])
        speed = (vx * vx + vy * vy) ** 0.5

        box = _base(header, frame_id, NS_BOX, track_id, lifetime_sec)
        box.type = Marker.CUBE
        box.pose.position.x = float(cx)
        box.pose.position.y = float(cy)
        box.pose.position.z = float(cz)
        box.scale.x = max(float(sx), MIN_BOX_EXTENT_M)
        box.scale.y = max(float(sy), MIN_BOX_EXTENT_M)
        box.scale.z = max(float(sz), MIN_BOX_EXTENT_M)
        # 半透明, 以便同时看到内部的点云
        if valid:
            box.color = ColorRGBA(r=1.0, g=0.35, b=0.1, a=0.35)
        else:
            # 速度未知的目标用灰色, 提醒使用方不能当作静止
            box.color = ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.30)
        array.markers.append(box)

        if valid and speed >= MIN_ARROW_SPEED:
            arrow = _base(header, frame_id, NS_VELOCITY, track_id, lifetime_sec)
            arrow.type = Marker.ARROW
            # 两点式: 免去从速度方向反解四元数
            arrow.points = [
                Point(x=float(cx), y=float(cy), z=float(cz)),
                Point(
                    x=float(cx + vx * VELOCITY_ARROW_SEC),
                    y=float(cy + vy * VELOCITY_ARROW_SEC),
                    z=float(cz),
                ),
            ]
            arrow.scale.x = 0.05  # 杆径
            arrow.scale.y = 0.12  # 箭头直径
            arrow.scale.z = 0.16  # 箭头长度
            arrow.color = ColorRGBA(r=1.0, g=0.9, b=0.1, a=0.95)
            array.markers.append(arrow)

        label = _base(header, frame_id, NS_LABEL, track_id, lifetime_sec)
        label.type = Marker.TEXT_VIEW_FACING
        label.pose.position.x = float(cx)
        label.pose.position.y = float(cy)
        label.pose.position.z = float(cz) + max(float(sz), MIN_BOX_EXTENT_M) / 2.0 + 0.18
        label.scale.z = 0.20
        label.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.95)
        if valid:
            label.text = "#%d  %.2f m/s" % (track_id, speed)
        else:
            label.text = "#%d  速度未知" % track_id
        array.markers.append(label)

    return array
