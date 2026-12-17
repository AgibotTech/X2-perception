"""Camera socket protocol, NV12 validation and DMA-buffer copying helpers.

These CPU helpers do not import ROS or initialize a GPU.
"""

import array
import collections
import json
import math
import mmap
import os
import socket
import struct
import time
from dataclasses import dataclass
from pathlib import Path

MAX_META = 65536
MAX_IMAGE = 128 * 1024 * 1024


def parse_meta(raw):
    """CDR1 alignment is relative to the payload, following dmabuf_source.cpp."""
    if len(raw) < 4 or raw[:2] not in (b"\x00\x00", b"\x00\x01") or raw[2:4] != b"\x00\x00":
        raise ValueError("unsupported CDR encapsulation")
    endian = "<" if raw[1] == 1 else ">"
    off = 4

    def rd(fmt):
        nonlocal off
        n = struct.calcsize(fmt)
        off = 4 + ((off - 4 + n - 1) // n) * n
        if off + n > len(raw):
            raise ValueError("truncated metadata")
        value = struct.unpack_from(endian + fmt, raw, off)[0]
        off += n
        return value

    sec, nsec, length = rd("i"), rd("I"), rd("I")
    if not 1 <= length <= MAX_META or off + length > len(raw):
        raise ValueError("invalid frame_id length")
    string = raw[off : off + length]
    if string[-1] != 0 or b"\0" in string[:-1]:
        raise ValueError("invalid CDR string")
    off += length
    out = dict(
        stamp_sec=sec,
        stamp_nsec=nsec,
        frame_id=string[:-1].decode("utf8"),
        sequence=rd("I"),
        meas_stamp_sec=rd("i"),
        meas_stamp_nsec=rd("I"),
        buffer_size=rd("I"),
        seq=rd("Q"),
        timestamp=rd("Q"),
        send_ts=rd("Q"),
    )
    for key in (
        "num_planes",
        "gpu_id",
        "total_size",
        "mem_type",
        "layout",
        "scanformat",
        "color_format",
    ):
        out[key] = rd("I")
    out["chroma_h"], out["chroma_v"] = rd("B"), rd("B")
    if not 1 <= out["num_planes"] <= 4:
        raise ValueError("invalid plane count")
    out["planes"] = []
    for _ in range(out["num_planes"]):
        p = {
            k: rd("I")
            for k in ("width", "height", "pitch", "offset", "psize", "secondfield", "blockheight")
        }
        p["flags"] = rd("Q")
        out["planes"].append(p)
    if nsec >= 10**9 or out["meas_stamp_nsec"] >= 10**9:
        raise ValueError("invalid nanosecond field")
    out.update(
        stamp_ns=sec * 10**9 + nsec,
        cdr_endian=endian,
        parsed_bytes=off,
        raw_bytes=len(raw),
        stamp_source="dma_buffer.header.stamp",
    )
    return out


def validate_nv12(meta):
    # Fail closed on unfamiliar layout; the deployed camera is pitch-linear NV12.
    if (
        meta["layout"] != 0
        or meta["num_planes"] != 2
        or meta["color_format"] not in (6, 7, 33, 34, 36)
    ):
        raise ValueError("only pitch-linear two-plane NV12 is supported")
    y, uv = meta["planes"]
    w, h = y["width"], y["height"]
    if w <= 0 or h <= 0 or w % 2 or h % 2 or uv["height"] != h // 2 or uv["width"] != w // 2:
        raise ValueError("invalid NV12 dimensions")
    if not 0 < meta["total_size"] <= MAX_IMAGE:
        raise ValueError("invalid image size")
    for p, row_bytes in ((y, w), (uv, w)):
        if p["pitch"] < row_bytes or p["psize"] < p["pitch"] * p["height"]:
            raise ValueError("invalid plane pitch/size")
        if p["offset"] + p["psize"] > meta["total_size"]:
            raise ValueError("plane outside buffer")
    return w, h


def close_fds(fds):
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


def recv_frame(sock):
    """Exact-sized recvmsg reads never cross a message boundary, even on streams.

    Collect SCM_RIGHTS on every fragment (including metadata); no recv() path can
    lose a descriptor. Caller owns returned fds. All partial-error fds are closed.
    """
    fds = []
    idx = None

    def exact(n):
        chunks = []
        while n:
            data, anc, flags, _ = sock.recvmsg(n, socket.CMSG_SPACE(16 * array.array("i").itemsize))
            for level, kind, payload in anc:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    a = array.array("i")
                    a.frombytes(payload[: len(payload) - len(payload) % a.itemsize])
                    fds.extend(a)
            if flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
                raise ValueError("truncated socket message/control")
            if not data:
                raise EOFError("camera stream ended mid-message")
            chunks.append(data)
            n -= len(data)
        return b"".join(chunks)

    try:
        kind, idx, length = struct.unpack("<III", exact(12))
        if kind != 1 or not 0 < length <= MAX_META:
            raise ValueError("invalid camera message type/length")
        raw = exact(length)
        if len(fds) != 1:
            raise ValueError("expected exactly one DMA-BUF fd")
        return idx, raw, fds
    except BaseException:
        try:
            if idx is not None:
                sock.sendall(struct.pack("<III", 2, idx, 0))
        finally:
            close_fds(fds)
        raise


# Replaced by the native GIL-releasing copy once the GPU runtime is loaded.
# The initial camera check also works before that runtime is available.
copy_pixels = lambda mapped: mapped[:]


def copy_frame(sock):
    idx, raw, fds = recv_frame(sock)
    received = time.monotonic_ns()
    try:
        meta = parse_meta(raw)
        validate_nv12(meta)
        with mmap.mmap(
            fds[0], meta["total_size"], prot=mmap.PROT_READ, flags=mmap.MAP_SHARED
        ) as mapped:
            pixels = copy_pixels(mapped)
        copied = time.monotonic_ns()
        return CameraFrame(meta["stamp_ns"], pixels, raw, meta, received, copied - received)
    finally:
        try:
            sock.sendall(struct.pack("<III", 2, idx, 0))
        finally:
            close_fds(fds)


@dataclass
class CameraFrame:
    stamp_ns: int
    pixels: bytes
    raw_meta: bytes = b""
    meta: dict = None
    received_ns: int = 0
    copy_elapsed_ns: int = 0


@dataclass
class Pending:
    stamp_ns: int
    payload: object
    received_ns: int
    incomplete: bool = False


class Pairer:
    """Caller synchronizes access. Header stamps only, one use per eye.

    Full-window selection waits until both eye watermarks exceed lidar + gate,
    or until the monotonic deadline. Eviction makes affected windows incomplete.
    """

    def __init__(
        self,
        camera_ms=30,
        lr_ms=10,
        wait_ms=200,
        eye_limit=8,
        byte_limit=128 * 1024 * 1024,
        pending_limit=8,
        jump_ms=5000,
    ):
        if min(camera_ms, lr_ms, wait_ms, eye_limit, byte_limit, pending_limit, jump_ms) <= 0:
            raise ValueError("limits must be positive")
        self.gate = int(camera_ms * 1e6)
        self.lr = int(lr_ms * 1e6)
        self.wait = int(wait_ms * 1e6)
        self.jump = int(jump_ms * 1e6)
        self.eye_limit, self.byte_limit, self.pending_limit = eye_limit, byte_limit, pending_limit
        self.eyes = {"left": [], "right": []}
        self.last = {"left": 0, "right": 0, "lidar": 0}
        self.evicted = {"left": 0, "right": 0}
        self.pending = collections.deque()
        self.stats = collections.Counter()
        self.bytes = 0
        self.held_bytes = 0  # matched frames awaiting TF / queued / active writer

    def release_pair(self, left, right):
        self.held_bytes -= len(left.pixels) + len(right.pixels)
        if self.held_bytes < 0:
            raise RuntimeError("pixel reservation accounting underflow")

    def accept_stamp(self, source, stamp):
        prev = self.last[source]
        if stamp <= 0:
            self.stats[source + "_invalid_stamp"] += 1
            return False
        if prev and abs(stamp - prev) > self.jump:
            self.stats[source + "_clock_jump"] += 1
            raise RuntimeError(source + " header clock jumped; stop this recording")
        if stamp <= prev:
            self.stats[source + "_duplicate_or_reverse"] += 1
            return False
        self.last[source] = stamp
        return True

    def evict(self, eye, reason):
        frame = self.eyes[eye].pop(0)
        self.bytes -= len(frame.pixels)
        self.evicted[eye] = max(self.evicted[eye], frame.stamp_ns)
        self.stats[eye + "_" + reason] += 1
        for p in self.pending:
            if abs(p.stamp_ns - frame.stamp_ns) <= self.gate:
                p.incomplete = True

    def add_camera(self, eye, frame):
        if not self.accept_stamp(eye, frame.stamp_ns):
            return False
        if len(frame.pixels) + self.held_bytes > self.byte_limit:
            self.evicted[eye] = frame.stamp_ns
            for p in self.pending:
                if abs(p.stamp_ns - frame.stamp_ns) <= self.gate:
                    p.incomplete = True
            self.stats[eye + "_oversize"] += 1
            return False
        self.eyes[eye].append(frame)
        self.bytes += len(frame.pixels)
        while len(self.eyes[eye]) > self.eye_limit:
            self.evict(eye, "overflow")
        while self.bytes + self.held_bytes > self.byte_limit:
            oldest = min(
                (e for e in self.eyes if self.eyes[e]), key=lambda e: self.eyes[e][0].stamp_ns
            )
            self.evict(oldest, "byte_overflow")
        return True

    def add_lidar(self, stamp, payload, now=None):
        if not self.accept_stamp("lidar", stamp):
            return False
        if len(self.pending) >= self.pending_limit:
            self.pending.popleft()
            self.stats["pending_overflow"] += 1
        incomplete = any(t >= stamp - self.gate for t in self.evicted.values())
        self.pending.append(
            Pending(stamp, payload, time.monotonic_ns() if now is None else now, incomplete)
        )
        return True

    def poll(self, now=None):
        now = time.monotonic_ns() if now is None else now
        result = []
        while self.pending:
            p = self.pending[0]
            watermarked = all(self.last[e] > p.stamp_ns + self.gate for e in self.eyes)
            if not watermarked and now - p.received_ns < self.wait:
                break
            self.pending.popleft()
            candidates = []
            for left_frame in self.eyes["left"]:
                for right_frame in self.eyes["right"]:
                    dl, dr = abs(left_frame.stamp_ns - p.stamp_ns), abs(
                        right_frame.stamp_ns - p.stamp_ns
                    )
                    skew = abs(left_frame.stamp_ns - right_frame.stamp_ns)
                    if max(dl, dr) <= self.gate and skew <= self.lr:
                        candidates.append(
                            (
                                (
                                    max(dl, dr),
                                    dl + dr,
                                    skew,
                                    left_frame.stamp_ns,
                                    right_frame.stamp_ns,
                                ),
                                left_frame,
                                right_frame,
                            )
                        )
            if candidates:
                _, left_frame, right_frame = min(candidates, key=lambda item: item[0])
                for eye, frame in (("left", left_frame), ("right", right_frame)):
                    self.eyes[eye].remove(frame)
                    self.bytes -= len(frame.pixels)
                self.held_bytes += len(left_frame.pixels) + len(right_frame.pixels)
                self.stats["paired"] += 1
                if p.incomplete:
                    self.stats["paired_incomplete_window"] += 1
                result.append(
                    (p, left_frame, right_frame, "watermark" if watermarked else "deadline")
                )
            else:
                self.stats["no_pair"] += 1
                if p.incomplete:
                    self.stats["no_pair_incomplete_window"] += 1
        # Future accepted lidar stamps are strictly increasing; these are unusable.
        floor = (self.pending[0].stamp_ns if self.pending else self.last["lidar"]) - self.gate
        for eye in self.eyes:
            while self.eyes[eye] and self.eyes[eye][0].stamp_ns < floor:
                self.evict(eye, "expired")
        return result


def atomic_bytes(path, data):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def atomic_json(path, obj):
    atomic_bytes(path, json.dumps(obj, indent=2, allow_nan=False).encode())


class FrameStore:
    def __init__(self, out_dir):
        self.path = Path(out_dir)
        self.path.mkdir(parents=True, exist_ok=False)
        self.manifest = []
        atomic_json(self.path / "manifest.json", [])

    def commit(self, entry, files, tf):
        """Only the atomic manifest replace commits a frame; orphan files are unreferenced."""
        idx = len(self.manifest)
        if entry["idx"] != idx:
            raise ValueError("nonsequential commit")
        for name, data in files.items():
            if Path(name).name != name or (self.path / name).exists():
                raise ValueError("unsafe or duplicate output file")
            atomic_bytes(self.path / name, data)
        if idx == 0:
            atomic_json(self.path / "tf.json", tf)
        updated = self.manifest + [entry]
        atomic_json(self.path / "manifest.json", updated)
        self.manifest = updated


def validate_tf(tf, source, target, stamp):
    if tf.get("parent") != target or tf.get("child") != source or not source or source == target:
        raise ValueError("TF frame direction mismatch")
    if tf.get("query_stamp_ns") != stamp or stamp <= 0:
        raise ValueError("TF query timestamp mismatch")
    values = tf.get("quat", []) + tf.get("t", [])
    if (
        len(tf.get("quat", [])) != 4
        or len(tf.get("t", [])) != 3
        or not all(math.isfinite(x) for x in values)
    ):
        raise ValueError("invalid TF values")
    if abs(sum(x * x for x in tf["quat"]) - 1) > 1e-3:
        raise ValueError("invalid TF quaternion")
    # TF2 may return stamp 0 for a static transform; dynamic result must match query.
    if tf.get("returned_stamp_ns") not in (0, stamp):
        raise ValueError("stale TF returned")
    return tf


def load_frame_tf(record_dir, entry):
    base = Path(record_dir)
    if entry.get("schema_version", 1) >= 2:
        name = entry.get("tf_file")
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("v2 frame missing safe per-frame TF path")
        with open(base / name) as f:
            tf = json.load(f)
        return validate_tf(
            tf, entry["lidar_frame_id"], entry["camera_target_frame"], entry["lidar_stamp_ns"]
        )
    with open(base / "tf.json") as f:
        return json.load(f)
