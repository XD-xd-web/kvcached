# SPDX-License-Identifier: Apache-2.0
"""Lock-free shared-memory telemetry for TP>1 native gate status reads.

When enabled with KVCACHED_NATIVE_SHM_TELEMETRY=1, each worker publishes its
local budget/mapped/free/pressure metrics into a fixed mmap slot using a
seqlock, allowing the scheduler's status and valve probes to read complete
multi-rank state in nanoseconds without collective RPCs.
"""

from __future__ import annotations

import mmap
import os
from pathlib import Path
import re
import struct
import tempfile
import time


SLOT_BYTES = 128
# (seq, ts_ns, flags, mapped, free, total, active_physical, non_kv, budget, charged, ok, rank)
_SLOT_STRUCT = struct.Struct('<QQqQqqqQQqQq')
_PAYLOAD_STRUCT = struct.Struct('<QqQqqqQQqQq')
_SEQ_STRUCT = struct.Struct('<Q')
_NONE_SENTINEL = -1
_FLAG_PRESSURE = 1 << 0
_FLAG_PEER_RELEASE = 1 << 1


def _sanitize(value: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value or 'default')).strip('_')
    return cleaned or 'default'


def default_shm_path(role: str, world_size: int, device_key: str = '') -> str:
    root = (os.getenv('KVCACHED_NATIVE_SHM_DIR')
            or os.getenv('KVCACHED_NATIVE_HANDOFF_DIR')
            or tempfile.gettempdir())
    name = f'gate_shm_{_sanitize(role)}_{int(world_size)}_{_sanitize(device_key)}.bin'
    return str(Path(root) / name)


def _encode_optional(value) -> int:
    if value is None:
        return _NONE_SENTINEL
    return int(value)


def _decode_optional(value: int):
    return None if value < 0 else int(value)


class GateTelemetryShm:
    """Fixed-slot seqlock shared memory region for per-rank gate status."""

    def __init__(self, path: str | os.PathLike[str], world_size: int, *,
                 clock_ns=None):
        world = int(world_size)
        if world <= 0:
            raise ValueError('world_size must be positive')
        self.path = Path(path)
        self.world_size = world
        self.total_bytes = world * SLOT_BYTES
        self._clock_ns = clock_ns or time.monotonic_ns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        self._fd = os.open(self.path, flags, 0o600)
        try:
            size = os.fstat(self._fd).st_size
            if size < self.total_bytes:
                os.ftruncate(self._fd, self.total_bytes)
            self._mm = mmap.mmap(self._fd, self.total_bytes,
                                 access=mmap.ACCESS_WRITE)
        except Exception:
            os.close(self._fd)
            raise

    def write_rank(self, rank: int, row: dict) -> None:
        """Publish one rank's status dictionary using a seqlock sequence."""
        rank = int(rank)
        if not 0 <= rank < self.world_size:
            raise ValueError(f'Rank {rank} out of range [0, {self.world_size})')
        if self._mm is None:
            return
        offset = rank * SLOT_BYTES
        prev_seq = _SEQ_STRUCT.unpack_from(self._mm, offset)[0]
        even_seq = prev_seq + 1 if (prev_seq & 1) else prev_seq
        odd_seq = even_seq + 1
        final_seq = even_seq + 2

        flags = ((_FLAG_PRESSURE if row.get('pressure') else 0)
                 | (_FLAG_PEER_RELEASE if row.get('peer_release_pending') else 0))
        ts_ns = int(self._clock_ns())
        mapped = max(0, int(row.get('mapped_bytes') or 0))
        free = _encode_optional(row.get('free_bytes'))
        total = _encode_optional(row.get('total_bytes'))
        active_phys = _encode_optional(row.get('active_physical_bytes'))
        non_kv = max(0, int(row.get('non_kv_bytes') or 0))
        budget = max(0, int(row.get('budget_bytes') or 0))
        charged = _encode_optional(row.get('charged_bytes'))
        ok = 1 if row.get('ok', True) else 0

        _SEQ_STRUCT.pack_into(self._mm, offset, odd_seq)
        _PAYLOAD_STRUCT.pack_into(
            self._mm, offset + 8, ts_ns, flags, mapped, free, total,
            active_phys, non_kv, budget, charged, ok, rank)
        _SEQ_STRUCT.pack_into(self._mm, offset, final_seq)

    def _read_slot(self, rank: int):
        if self._mm is None:
            return None
        offset = rank * SLOT_BYTES
        for _ in range(4):
            seq1 = _SEQ_STRUCT.unpack_from(self._mm, offset)[0]
            if seq1 == 0 or (seq1 & 1):
                continue
            fields = _SLOT_STRUCT.unpack_from(self._mm, offset)
            seq2 = _SEQ_STRUCT.unpack_from(self._mm, offset)[0]
            if fields[0] != seq1 or seq2 != seq1:
                continue
            return fields
        return None

    def read_all(self, max_age_s: float = 2.0) -> list[dict] | None:
        """Read fresh status rows for all ranks, or return None on miss/stale."""
        if self._mm is None:
            return None
        max_age_ns = None if max_age_s is None else max(0, int(float(max_age_s) * 1e9))
        now_ns = int(self._clock_ns())
        rows = []
        for rank in range(self.world_size):
            fields = self._read_slot(rank)
            if fields is None:
                return None
            (_seq, ts_ns, flags, mapped, free, total, active_phys,
             non_kv, budget, charged, ok, slot_rank) = fields
            if ok != 1 or slot_rank != rank:
                return None
            if max_age_ns is not None and (now_ns - ts_ns) > max_age_ns:
                return None
            rows.append(dict(
                rank=rank,
                action='status',
                ok=True,
                pressure=bool(flags & _FLAG_PRESSURE),
                peer_release_pending=bool(flags & _FLAG_PEER_RELEASE),
                reclaimed=0,
                mapped_bytes=int(mapped),
                free_bytes=_decode_optional(free),
                total_bytes=_decode_optional(total),
                active_physical_bytes=_decode_optional(active_phys),
                non_kv_bytes=int(non_kv),
                budget_bytes=int(budget),
                charged_bytes=_decode_optional(charged),
            ))
        return rows

    def close(self) -> None:
        mm = getattr(self, '_mm', None)
        fd = getattr(self, '_fd', None)
        self._mm = None
        self._fd = None
        if mm is not None:
            try:
                mm.close()
            except Exception:  # noqa: BLE001
                pass
        if fd is not None:
            try:
                os.close(fd)
            except Exception:  # noqa: BLE001
                pass
