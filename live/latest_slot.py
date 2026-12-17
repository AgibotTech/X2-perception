"""Bounded, nonblocking latest-value transport between local processes.

The file lock protects both header and payload. Readers return an owning bytes
snapshot, so the writer can reuse either slot after the lock is released.
"""

import fcntl
import mmap
import os
import struct


class LatestSlot:
    HEADER = struct.Struct("<QQQ")  # sequence, active slot, payload length

    def __init__(self, path, capacity, *, create=False):
        self.capacity = capacity
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        self.fd = os.open(path, flags, 0o600)
        size = self.HEADER.size + 2 * capacity
        try:
            if create:
                os.ftruncate(self.fd, size)
            if os.fstat(self.fd).st_size != size:
                raise ValueError("Shared-slot size mismatch")
            self.memory = mmap.mmap(self.fd, size)
        except BaseException:
            os.close(self.fd)
            raise

    def write(self, *parts):
        """Return the new sequence, or None if a reader currently owns the lock."""
        views = [memoryview(part).cast("B") for part in parts]
        length = sum(len(view) for view in views)
        if length > self.capacity:
            raise ValueError("Shared-slot payload exceeds capacity")
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            sequence, active, _ = self.HEADER.unpack_from(self.memory)
            active = 1 - active
            offset = self.HEADER.size + active * self.capacity
            for view in views:
                self.memory[offset : offset + len(view)] = view
                offset += len(view)
            sequence += 1
            self.HEADER.pack_into(self.memory, 0, sequence, active, length)
            return sequence
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def read(self, after=0):
        """Return (sequence, owning payload), or None for no new/available value."""
        try:
            fcntl.flock(self.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            sequence, active, length = self.HEADER.unpack_from(self.memory)
            if sequence <= after:
                return None
            if active > 1 or length > self.capacity:
                raise ValueError("Corrupt shared-slot header")
            offset = self.HEADER.size + active * self.capacity
            return sequence, self.memory[offset : offset + length]
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def close(self):
        self.memory.close()
        os.close(self.fd)
