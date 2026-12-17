"""把 map 坐标系逐实例语义点打包为调试 PointCloud2。"""

from array import array as byte_array

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField


POINT_STEP = 32
POINT_FIELDS = [
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name="confidence", offset=16, datatype=PointField.FLOAT32, count=1),
    PointField(name="class_id", offset=20, datatype=PointField.INT32, count=1),
    PointField(name="track_id", offset=24, datatype=PointField.INT32, count=1),
    PointField(name="is_dynamic", offset=28, datatype=PointField.INT32, count=1),
]
GROUND_CLASS_ID = -1
STATIC_OBSTACLE_CLASS_ID = -2
UNKNOWN_CLASS_ID = -3
GROUND_RGB = (48, 200, 80)
STATIC_OBSTACLE_RGB = (255, 144, 32)
UNKNOWN_RGB = (128, 128, 128)

POINT_DTYPE = np.dtype(
    {
        "names": [
            "x",
            "y",
            "z",
            "rgb",
            "confidence",
            "class_id",
            "track_id",
            "is_dynamic",
        ],
        "formats": [
            np.float32,
            np.float32,
            np.float32,
            np.float32,
            np.float32,
            np.int32,
            np.int32,
            np.int32,
        ],
        "offsets": [0, 4, 8, 12, 16, 20, 24, 28],
        "itemsize": POINT_STEP,
    }
)


def _class_rgb(class_ids, dynamic):
    """生成稳定语义颜色；地面、静态障碍和动态目标使用固定颜色。"""
    class_ids = np.asarray(class_ids, dtype=np.int32)
    hashed = class_ids.astype(np.uint32)
    red = ((hashed * 73 + 61) % 192 + 32).astype(np.uint32)
    green = ((hashed * 151 + 47) % 192 + 32).astype(np.uint32)
    blue = ((hashed * 199 + 89) % 192 + 32).astype(np.uint32)
    for class_id, color in (
        (GROUND_CLASS_ID, GROUND_RGB),
        (STATIC_OBSTACLE_CLASS_ID, STATIC_OBSTACLE_RGB),
        (UNKNOWN_CLASS_ID, UNKNOWN_RGB),
    ):
        selected = class_ids == class_id
        red[selected], green[selected], blue[selected] = color
    red[dynamic] = 255
    green[dynamic] = 48
    blue[dynamic] = 48
    packed = (red << 16) | (green << 8) | blue
    return packed.view(np.float32)


def _empty_cloud(header):
    cloud = PointCloud2()
    cloud.header = header
    cloud.height = 1
    cloud.width = 0
    cloud.fields = POINT_FIELDS
    cloud.is_bigendian = False
    cloud.point_step = POINT_STEP
    cloud.row_step = 0
    cloud.is_dense = True
    cloud.data = byte_array("B")
    return cloud


def scene_labels(obstacle):
    """把逐点障碍标签转成保留 class_id，地面为 -1，静态障碍为 -2。"""
    obstacle = np.asarray(obstacle, dtype=bool)
    return np.where(
        obstacle,
        STATIC_OBSTACLE_CLASS_ID,
        GROUND_CLASS_ID,
    ).astype(np.int32)


def build_semantic_point_cloud(
    header,
    points_in_map,
    classes,
    confidences,
    track_ids,
    dynamic_classes,
    max_points=200_000,
    scene_points=None,
    scene_obstacle=None,
    scene_state=None,
):
    """构建语义点云；实例点按实例对应，场景点按逐点标签展开。"""
    if not (len(points_in_map) == len(classes) == len(confidences) == len(track_ids)):
        raise ValueError("语义点、类别、置信度和 track_id 数量必须一致")
    if max_points <= 0:
        raise ValueError("max_points 必须大于 0")

    counts = np.asarray([len(points) for points in points_in_map], dtype=np.int64)
    blocks = []
    if counts.sum():
        blocks.append(
            (
                np.vstack(points_in_map).astype(np.float32, copy=False),
                np.repeat(np.asarray(classes, dtype=np.int32), counts),
                np.repeat(np.asarray(confidences, dtype=np.float32), counts),
                np.repeat(np.asarray(track_ids, dtype=np.int32), counts),
            )
        )
    if scene_points is not None and len(scene_points):
        scene_xyz = np.asarray(scene_points, dtype=np.float32)
        if scene_obstacle is None or len(scene_obstacle) != len(scene_xyz):
            raise ValueError("场景点必须提供等长的障碍标签")
        labels = scene_labels(scene_obstacle)
        confidence = np.ones(len(scene_xyz), dtype=np.float32)
        if scene_state is not None:
            state = np.asarray(scene_state, dtype=np.int8)
            if state.shape != (len(scene_xyz),):
                raise ValueError("scene_state must match scene points")
            labels[state < 0] = UNKNOWN_CLASS_ID
            confidence[state < 0] = 0.0
        blocks.append(
            (
                scene_xyz,
                labels,
                confidence,
                np.full(len(scene_xyz), -1, dtype=np.int32),
            )
        )
    if not blocks:
        return _empty_cloud(header)

    xyz = np.vstack([block[0] for block in blocks])
    per_class = np.concatenate([block[1] for block in blocks])
    per_confidence = np.concatenate([block[2] for block in blocks])
    per_track = np.concatenate([block[3] for block in blocks])
    dynamic = np.isin(
        per_class,
        np.fromiter(dynamic_classes, dtype=np.int32),
    )

    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    per_class = per_class[finite]
    per_confidence = per_confidence[finite]
    per_track = per_track[finite]
    dynamic = dynamic[finite]
    if len(xyz) == 0:
        return _empty_cloud(header)

    was_downsampled = len(xyz) > max_points
    if was_downsampled:
        indices = np.linspace(
            0,
            len(xyz) - 1,
            max_points,
            dtype=np.int64,
        )
        xyz = xyz[indices]
        per_class = per_class[indices]
        per_confidence = per_confidence[indices]
        per_track = per_track[indices]
        dynamic = dynamic[indices]

    output = np.empty(len(xyz), dtype=POINT_DTYPE)
    output["x"] = xyz[:, 0]
    output["y"] = xyz[:, 1]
    output["z"] = xyz[:, 2]
    output["rgb"] = _class_rgb(per_class, dynamic)
    output["confidence"] = per_confidence
    output["class_id"] = per_class
    output["track_id"] = per_track
    output["is_dynamic"] = dynamic.astype(np.int32)

    cloud = PointCloud2()
    cloud.header = header
    cloud.height = 1
    cloud.width = len(output)
    cloud.fields = POINT_FIELDS
    cloud.is_bigendian = False
    cloud.point_step = POINT_STEP
    cloud.row_step = POINT_STEP * cloud.width
    cloud.is_dense = not was_downsampled
    payload = byte_array("B")
    payload.frombytes(output.tobytes())
    cloud.data = payload
    return cloud
