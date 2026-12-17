"""GridMap 的坐标索引、滚动窗口与列主序 wire 编码。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridGeometry:
    length: float = 8.0
    resolution: float = 0.05

    @property
    def size(self):
        return int(round(self.length / self.resolution))

    def snap_center(self, x, y):
        r = self.resolution
        return round(x / r) * r, round(y / r) * r

    def world_to_grid(self, x, y, center):
        n = self.size
        edge_x = center[0] + (n - 1) * self.resolution / 2.0
        edge_y = center[1] + (n - 1) * self.resolution / 2.0
        i = np.rint((edge_x - np.asarray(x)) / self.resolution).astype(np.int32)
        j = np.rint((edge_y - np.asarray(y)) / self.resolution).astype(np.int32)
        return i, j

    def grid_to_world(self, i, j, center):
        n = self.size
        x = center[0] + ((n - 1) / 2.0 - np.asarray(i)) * self.resolution
        y = center[1] + ((n - 1) / 2.0 - np.asarray(j)) * self.resolution
        return x, y


def wire_flat(matrix):
    """grid_map 使用 data[col*rows+row]。"""
    return np.asarray(matrix, dtype=np.float32).reshape(-1, order="F")


def wire_unflat(flat, rows, cols):
    return np.asarray(flat, dtype=np.float32).reshape((rows, cols), order="F")


def roll_array(array, shift_i, shift_j, fill):
    """移动 rolling window，并清除新暴露区域，禁止环绕数据泄漏。"""
    if abs(shift_i) >= array.shape[0] or abs(shift_j) >= array.shape[1]:
        return np.full_like(array, fill)
    out = np.roll(array, (shift_i, shift_j), axis=(0, 1))
    if shift_i > 0:
        out[:shift_i, :] = fill
    elif shift_i < 0:
        out[shift_i:, :] = fill
    if shift_j > 0:
        out[:, :shift_j] = fill
    elif shift_j < 0:
        out[:, shift_j:] = fill
    return out
