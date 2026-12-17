"""共享的 ROS Image 与时间戳工具。"""

from array import array as byte_array

import numpy as np
from sensor_msgs.msg import Image


def stamp_ns(header):
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def image_to_numpy(msg: Image):
    encodings = {
        "mono8": (np.uint8, 1),
        "rgb8": (np.uint8, 3),
        "bgr8": (np.uint8, 3),
        "32FC1": (np.float32, 1),
    }
    if msg.encoding not in encodings:
        raise ValueError(f"不支持图像编码: {msg.encoding}")
    dtype, channels = encodings[msg.encoding]
    itemsize = np.dtype(dtype).itemsize
    row_items = msg.width * channels
    if msg.step < row_items * itemsize or msg.step % itemsize:
        raise ValueError(f"图像步长无效: encoding={msg.encoding} step={msg.step}")
    rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // itemsize)
    image = rows[:, :row_items]
    if channels > 1:
        image = image.reshape(msg.height, msg.width, channels)
    else:
        image = image.reshape(msg.height, msg.width)
    return image


def image_to_bgr(msg: Image):
    import cv2

    image = image_to_numpy(msg)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgr8":
        return image.copy()
    if msg.encoding == "mono8":
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"无法转为 BGR: {msg.encoding}")


def make_image_message(header, shape, dtype, encoding):
    """创建固定尺寸消息及其可写 ndarray；array.array 是 rosidl 快速路径。"""
    dtype = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dtype.itemsize
    storage = byte_array("B", bytes(nbytes))
    view = np.frombuffer(storage, dtype=dtype).reshape(shape)
    msg = Image()
    msg.header = header
    msg.height, msg.width = shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = False
    msg.step = int(view.strides[0])
    msg.data = storage
    return msg, view


def copy_to_message(view, source):
    source = np.asarray(source)
    if source.shape != view.shape or source.dtype != view.dtype:
        raise ValueError(
            f"消息缓冲区不匹配: dst={view.shape}/{view.dtype} " f"src={source.shape}/{source.dtype}"
        )
    np.copyto(view, source)


def numpy_to_image(array, header, encoding):
    data = np.ascontiguousarray(array)
    msg, view = make_image_message(header, data.shape, data.dtype, encoding)
    np.copyto(view, data)
    return msg
