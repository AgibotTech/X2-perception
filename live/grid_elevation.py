"""逐帧高程图：保留每格离地最高的有效返回点，不做空洞填充。"""

import math

import numpy as np


def build_layers(
    points,
    rotation,
    translation,
    ground,
    resolution,
    x_min,
    x_max,
    y_min,
    y_max,
    *,
    minimum=-0.15,
    maximum=1.6,
):
    width = math.ceil((x_max - x_min) / resolution)
    height = math.ceil((y_max - y_min) / resolution)
    elevation = np.full(width * height, np.nan, np.float32)
    relative = elevation.copy()
    if ground is not None and len(points):
        # Optical -> published grid frame: forward, left, up.
        x, y, z = points["z"], -points["x"], -points["y"]
        above = (
            points["x"].astype(np.float64) * rotation[2, 0]
            + points["y"].astype(np.float64) * rotation[2, 1]
            + points["z"].astype(np.float64) * rotation[2, 2]
            + translation[2]
            - ground
        )
        keep = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(z)
            & np.isfinite(above)
            & (x >= x_min)
            & (x < x_max)
            & (y >= y_min)
            & (y < y_max)
            & (above >= minimum)
            & (above <= maximum)
        )
        indices = np.flatnonzero(keep)
        col = np.floor((x[keep] - x_min) / resolution).astype(np.int64)
        row = np.floor((y[keep] - y_min) / resolution).astype(np.int64)
        cell = row * width + col
        highest = np.full(width * height, -np.inf)
        np.maximum.at(highest, cell, above[keep])
        top = above[keep] == highest[cell]
        winner = np.full(width * height, -1, np.int64)
        np.maximum.at(winner, cell[top], indices[top])
        valid = winner >= 0
        elevation[valid] = z[winner[valid]]
        relative[valid] = above[winner[valid]]
    # grid_map matrix rows are descending X, columns descending Y.
    # OccupancyGrid uses ascending Y rows / ascending X columns.
    return {
        name: values.reshape(height, width)[::-1, ::-1].T.copy()
        for name, values in [("elevation", elevation), ("height_above_ground", relative)]
    }


def build_message(header, layers, resolution, x_min, y_min):
    from array import array
    from grid_map_msgs.msg import GridMap
    from std_msgs.msg import Float32MultiArray, MultiArrayDimension

    rows, cols = layers["elevation"].shape
    msg = GridMap()
    msg.header = header
    msg.info.resolution = float(resolution)
    msg.info.length_x = float(rows * resolution)
    msg.info.length_y = float(cols * resolution)
    msg.info.pose.position.x = float(x_min + msg.info.length_x / 2)
    msg.info.pose.position.y = float(y_min + msg.info.length_y / 2)
    msg.info.pose.orientation.w = 1.0
    msg.layers = list(layers)
    msg.basic_layers = ["elevation"]
    for matrix in layers.values():
        layer = Float32MultiArray()
        layer.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        layer.data = array("f", np.asarray(matrix, np.float32).ravel(order="F").tobytes())
        msg.data.append(layer)
    msg.outer_start_index = msg.inner_start_index = 0
    return msg


def surface_points(layers, resolution, x_min, y_min, maximum=1.6):
    """标准 PointCloud2 的单格单点表面，便于直接在 Foxglove 查看。"""
    matrix = layers["elevation"]
    row, col = np.nonzero(np.isfinite(matrix))
    points = np.zeros(len(row), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    points["x"] = x_min + (matrix.shape[0] - row - 0.5) * resolution
    points["y"] = y_min + (matrix.shape[1] - col - 0.5) * resolution
    points["z"] = matrix[row, col]
    color = np.clip(layers["height_above_ground"][row, col] / maximum, 0, 1)
    red = (255 * color).astype(np.uint32)
    blue = (255 * (1 - color)).astype(np.uint32)
    points["rgb"] = (red << 16) | blue
    return points
