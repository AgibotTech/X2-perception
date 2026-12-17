"""Planar view of the fused map and current depth-supported person detections."""

from array import array
import math
import numpy as np
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray


def occupancy_message(header, geometry, snapshot):
    msg = OccupancyGrid()
    msg.header = header
    msg.info.map_load_time = header.stamp
    msg.info.resolution = float(geometry.resolution)
    msg.info.width = msg.info.height = geometry.size
    half = geometry.size * geometry.resolution / 2.0
    msg.info.origin.position.x = float(snapshot["center"][0] - half)
    msg.info.origin.position.y = float(snapshot["center"][1] - half)
    msg.info.origin.orientation.w = 1.0
    if "_occupancy" in snapshot:
        msg.data = array("b", snapshot["_occupancy"].tobytes())
        return msg
    # GridMap: descending X rows, descending Y columns. Occupancy: ascending Y rows/X columns.
    cells = np.full((geometry.size, geometry.size), -1, np.int8)
    cells[snapshot["freespace"] == 1.0] = 0
    cells[snapshot["semantic"] == 1.0] = 0
    cells[snapshot["semantic"] == 2.0] = 100
    msg.data = array("b", cells[::-1, ::-1].T.copy().ravel().tobytes())
    return msg


def person_markers(header, instances, geometry, center):
    result = MarkerArray()
    clear = Marker()
    clear.header = header
    clear.action = Marker.DELETEALL
    result.markers.append(clear)
    half = geometry.size * geometry.resolution / 2.0
    for index, (points, cls, confidence, track_id) in enumerate(instances):
        if int(cls) != 0 or not len(points):
            continue
        pts = np.asarray(points)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if not len(pts):
            continue
        lo, hi = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
        cx, cy = (lo + hi) / 2.0
        if abs(cx - center[0]) >= half or abs(cy - center[1]) >= half:
            continue
        # Enclose visible horizontal footprint; this is not an estimated full body contour.
        rx, ry = np.maximum((hi - lo) / 2.0 + 0.10, 0.20)
        for kind in ("ring", "label"):
            m = Marker()
            m.header = header
            m.ns = "person_" + kind
            m.id = index
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.lifetime.nanosec = 500000000
            m.color.r = 1.0
            m.color.g = 0.25
            m.color.b = 0.05
            m.color.a = 1.0
            if kind == "ring":
                m.type = Marker.LINE_STRIP
                m.scale.x = 0.04
                m.points = [
                    Point(x=float(cx + rx * math.cos(t)), y=float(cy + ry * math.sin(t)), z=0.04)
                    for t in np.linspace(0.0, 2.0 * math.pi, 49)
                ]
            else:
                m.type = Marker.TEXT_VIEW_FACING
                m.pose.position.x = float(cx)
                m.pose.position.y = float(cy + ry + 0.15)
                m.pose.position.z = 0.08
                m.scale.z = 0.18
                m.text = f"person #{track_id} {confidence:.2f}"
            result.markers.append(m)
    return result
