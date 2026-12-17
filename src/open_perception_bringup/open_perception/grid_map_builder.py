"""把内部地图快照编码为标准 grid_map_msgs/GridMap。"""

from array import array as float_array

import numpy as np
from grid_map_msgs.msg import GridMap, GridMapInfo
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from open_perception.grid_layout import wire_flat


GRID_MAP_TOPIC = "/open_perception/grid_map"
LAYER_ORDER = ("elevation", "semantic", "freespace", "dynamic")
BASIC_LAYERS = ("elevation",)
TERRAIN_LAYERS = (
    "ground_elevation",
    "ground_slope",
    "ground_roughness",
    "ground_step",
    "ground_confidence",
)


def _layer_to_multiarray(matrix, packed=None):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"GridMap layer 必须是二维数组: shape={matrix.shape}")
    rows, cols = matrix.shape
    layout = [
        MultiArrayDimension(
            label="column_index",
            size=cols,
            stride=rows * cols,
        ),
        MultiArrayDimension(
            label="row_index",
            size=rows,
            stride=rows,
        ),
    ]
    payload = float_array("f")
    payload.frombytes((wire_flat(matrix) if packed is None else packed).tobytes())
    msg = Float32MultiArray()
    msg.layout.dim = layout
    msg.layout.data_offset = 0
    msg.data = payload
    return msg


def build_grid_map_message(header, geometry, snapshot):
    """构建已物理对齐、start index 为零的 GridMap 消息。"""
    if snapshot["center"] is None:
        raise ValueError("地图中心尚未初始化")
    shape = (geometry.size, geometry.size)
    layers = LAYER_ORDER + tuple(name for name in TERRAIN_LAYERS if name in snapshot)
    for name in layers:
        if name not in snapshot:
            raise ValueError(f"地图快照缺少 layer: {name}")
        if np.shape(snapshot[name]) != shape:
            raise ValueError(
                f"layer 尺寸不匹配: {name}={np.shape(snapshot[name])}, " f"expected={shape}"
            )

    span = geometry.size * geometry.resolution
    info = GridMapInfo()
    info.resolution = float(geometry.resolution)
    info.length_x = float(span)
    info.length_y = float(span)
    info.pose.position.x = float(snapshot["center"][0])
    info.pose.position.y = float(snapshot["center"][1])
    info.pose.position.z = 0.0
    info.pose.orientation.w = 1.0

    msg = GridMap()
    msg.header = header
    msg.info = info
    msg.layers = list(layers)
    msg.basic_layers = list(BASIC_LAYERS)
    packed = snapshot.get("_wire_layers", {})
    msg.data = [_layer_to_multiarray(snapshot[name], packed.get(name)) for name in layers]
    msg.outer_start_index = 0
    msg.inner_start_index = 0
    return msg
