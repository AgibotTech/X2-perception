"""Build rolling map snapshots with optional dynamic separation."""

import numpy as np


def build_map_snapshot(elevation_fusion, dynamic_layer, stamp_sec, include_ground=False):
    """With dynamic_layer=None, keep a neutral compatibility layer without rasterizing."""
    if elevation_fusion._cuda_snapshot is not None and dynamic_layer is None:
        packed, occupancy = elevation_fusion._cuda_snapshot
        names = ("elevation", "semantic", "freespace", "dynamic")
        result = dict(zip(names, packed[:4]))
        result.update(center=elevation_fusion.center,
                      _wire_layers=dict(zip(names, packed[4:])), _occupancy=occupancy)
        if include_ground:
            result.update({name: layer.copy() for name, layer in elevation_fusion.terrain.items()})
        return result
    elevation, semantic, freespace = elevation_fusion.snapshot()
    observed = np.isfinite(elevation)
    dynamic = np.full(elevation.shape, np.nan, np.float32)
    dynamic[observed] = 0.0
    if dynamic_layer is not None:
        dynamic_occupied = dynamic_layer.rasterize(elevation_fusion.center, stamp_sec)
        dynamic[dynamic_occupied] = 1.0
    result = {
        "center": elevation_fusion.center,
        "elevation": elevation,
        "semantic": semantic,
        "freespace": freespace,
        "dynamic": dynamic,
    }
    if include_ground:
        result.update({name: layer.copy() for name, layer in elevation_fusion.terrain.items()})
    return result
