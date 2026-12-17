"""Optional DMA-BUF -> owning CUDA snapshot, with ACK before frame processing.

No camera buffer is retained while waiting for stereo inference. The bounded
native pool keeps each selected snapshot immutable until its Python owner dies.
"""

import ctypes
from pathlib import Path
import struct
import threading
import time
import weakref


class CameraRuntime:
    def __init__(self):
        self.library = ctypes.CDLL(str(Path(__file__).with_name("libffs_camera_cuda.so")))
        lib = self.library
        lib.ffs_camera_create.restype = ctypes.c_void_p
        lib.ffs_camera_destroy.argtypes = [ctypes.c_void_p]
        lib.ffs_camera_error.argtypes = [ctypes.c_void_p]
        lib.ffs_camera_error.restype = ctypes.c_char_p
        lib.ffs_camera_snapshot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.ffs_camera_snapshot.restype = ctypes.c_void_p
        lib.ffs_camera_pointer.argtypes = [ctypes.c_void_p]
        lib.ffs_camera_pointer.restype = ctypes.c_size_t
        lib.ffs_camera_release.argtypes = [ctypes.c_void_p]
        lib.ffs_camera_download.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.ffs_camera_download.restype = ctypes.c_int
        self.handle = lib.ffs_camera_create()
        if not self.handle:
            raise RuntimeError("Cannot create CUDA camera snapshot runtime")
        self._finalizer = weakref.finalize(self, lib.ffs_camera_destroy, self.handle)

    def snapshot(self, fd, meta):
        values = [meta[k] for k in ("gpu_id", "total_size", "mem_type", "color_format")]
        values += [
            p[k] for p in meta["planes"] for k in ("width", "height", "pitch", "offset", "psize")
        ]
        packed = (ctypes.c_uint32 * len(values))(*values)
        lease = self.library.ffs_camera_snapshot(self.handle, fd, packed)
        if not lease:
            raise RuntimeError(self.library.ffs_camera_error(self.handle).decode())
        return DeviceFrame(self, lease, meta["total_size"])


def _release(owner, lease):
    owner.library.ffs_camera_release(lease)


class DeviceFrame:
    def __init__(self, owner, lease, source_bytes):
        self.owner, self.lease, self.source_bytes = owner, lease, source_bytes
        self.device_pointer = owner.library.ffs_camera_pointer(lease)
        self._finalizer = weakref.finalize(self, _release, owner, lease)

    def __len__(self):
        return self.source_bytes

    def download(self):
        """Offline parity only; the live device path never calls this method."""
        output = ctypes.create_string_buffer(2048 * 1536 * 3 // 2)
        if self.owner.library.ffs_camera_download(self.lease, output):
            raise RuntimeError("Camera snapshot download failed")
        return output.raw


def install(recorder):
    local = threading.local()
    validate = recorder.validate_nv12

    def copy_frame(sock):
        index, raw, fds = recorder.recv_frame(sock)
        received = time.monotonic_ns()
        try:
            meta = recorder.parse_meta(raw)
            validate(meta)
            if not hasattr(local, "runtime"):
                local.runtime = CameraRuntime()
            snapshot = local.runtime.snapshot(fds[0], meta)
            return recorder.CameraFrame(
                meta["stamp_ns"], snapshot, raw, meta, received, time.monotonic_ns() - received
            )
        finally:
            try:
                sock.sendall(struct.pack("<III", 2, index, 0))
            finally:
                recorder.close_fds(fds)

    recorder.copy_frame = copy_frame
