# SPDX-License-Identifier: Apache-2.0
"""Asynchronous write-through Host DRAM KV caches for TP>1 native elastic workers.

Provides two bounded LRU host managers backed by tensor.copy_() + dedicated
NPU D2H/H2D streams:
- AsyncHostOffloadManager: block_id-keyed mirrors (KVCACHED_NATIVE_ASYNC_HOST_OFFLOAD=1)
- HashHostOffloadManager: content-addressed block_hash L2 cache decoupled from HBM
  block_id lifetimes, supporting arbitrary dst_block_id and hybrid group restoration
  (KVCACHED_NATIVE_HOST_L2=1).
"""

from __future__ import annotations

from collections import OrderedDict
import queue
import threading


def _default_copy_d2h(src_buf, length: int):
    import torch

    if hasattr(src_buf, 'is_pinned'):
        try:
            host = torch.empty(length, dtype=torch.uint8, pin_memory=True)
        except Exception:  # noqa: BLE001
            host = torch.empty(length, dtype=torch.uint8)
        host.copy_(src_buf, non_blocking=True)
        return host
    return bytes(src_buf[:length])


def _default_copy_h2d(dst_storage, offset: int, host_buf, length: int) -> None:
    if hasattr(dst_storage, 'copy_') or hasattr(dst_storage, '__getitem__'):
        dst_slice = dst_storage[offset:offset + length]
        if hasattr(dst_slice, 'copy_'):
            dst_slice.copy_(host_buf, non_blocking=True)
            return
    dst_storage[offset:offset + length] = host_buf[:length]


def ordered_group_spans(layout, group_id: int, block_id: int) -> list[tuple[str, int, int]]:
    """Return deduplicated (storage, start, end) intervals for (group_id, block_id)."""
    seen = set()
    result = []
    gid = int(group_id)
    bid = int(block_id)
    for span in layout.spans:
        if span.group_id != gid or bid >= span.num_blocks:
            continue
        start, end = span.interval(bid)
        item = (span.storage, start, end)
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


class _BaseHostOffloadManager:
    """Shared worker-thread, stream-sync, and LRU accounting boilerplate."""

    def __init__(self, budget_bytes: int, *,
                 copy_d2h=None, copy_h2d=None, sync_fn=None,
                 sync_d2h=None, sync_h2d=None, thread_init=None,
                 thread_name: str = 'kvcached-host-offload'):
        self._budget_bytes = max(0, int(budget_bytes))
        self._copy_d2h = copy_d2h or _default_copy_d2h
        self._copy_h2d = copy_h2d or _default_copy_h2d
        self._sync_d2h = sync_d2h or sync_fn
        self._sync_h2d = sync_h2d or sync_fn
        self._thread_init = thread_init
        self._init_error = None
        self._lock = threading.Lock()
        self._entries: OrderedDict = OrderedDict()
        self._bytes = 0
        self._pending: set = set()
        self._mirrored_total = 0
        self._restored_total = 0
        self._evicted_total = 0
        self._invalidated_inflight = 0
        self._queue: queue.Queue = queue.Queue()
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop, name=thread_name, daemon=True)
        self._worker.start()

    def _evict_to_fit(self, incoming_bytes: int) -> None:
        while self._entries and (self._bytes + incoming_bytes) > self._budget_bytes:
            _old_key, evicted = self._entries.popitem(last=False)
            self._bytes -= evicted['bytes']
            self._evicted_total += 1

    def _process_item(self, item) -> None:
        raise NotImplementedError

    def _worker_loop(self) -> None:
        if self._thread_init is not None:
            try:
                self._thread_init()
            except Exception as error:  # noqa: BLE001
                with self._lock:
                    self._init_error = repr(error)[:160]
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                self._process_item(item)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Wait for all currently queued background copies to complete."""
        self._queue.join()

    def status(self) -> dict:
        with self._lock:
            return dict(
                blocks=len(self._entries),
                bytes=self._bytes,
                budget_bytes=self._budget_bytes,
                pending=len(self._pending),
                mirrored_total=self._mirrored_total,
                restored_total=self._restored_total,
                evicted_total=self._evicted_total,
                invalidated_inflight=self._invalidated_inflight,
                init_error=self._init_error,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._worker.join(timeout=2.0)


class AsyncHostOffloadManager(_BaseHostOffloadManager):
    """Thread-safe bounded LRU host store keyed by HBM block_id."""

    def __init__(self, budget_bytes: int, **kwargs):
        self._gens: dict[int, int] = {}
        super().__init__(budget_bytes, thread_name='kvcached-host-offload', **kwargs)

    def enqueue_mirror(self, block_specs: dict) -> int:
        """Schedule background D2H copies for {block_id: (hash, pages, segments)}."""
        if not block_specs or self._budget_bytes <= 0:
            return 0
        queued = 0
        with self._lock:
            if self._closed:
                return 0
            for block_id, spec in block_specs.items():
                block_hash, required_pages, segments = spec
                existing = self._entries.get(block_id)
                if existing is not None and existing['hash'] == block_hash:
                    self._entries.move_to_end(block_id)
                    continue
                if block_id in self._pending:
                    continue
                gen = self._gens.get(block_id, 0) + 1
                self._gens[block_id] = gen
                self._pending.add(block_id)
                self._queue.put((block_id, gen, block_hash, required_pages, segments))
                queued += 1
        return queued

    def _process_item(self, item) -> None:
        block_id, gen, block_hash, required_pages, segments = item
        try:
            with self._lock:
                if (self._init_error is not None
                        or self._closed
                        or self._gens.get(block_id) != gen):
                    self._pending.discard(block_id)
                    if self._gens.get(block_id) != gen:
                        self._invalidated_inflight += 1
                    return
            copied_segments = []
            total_bytes = 0
            for key, offset, length, src_buf in segments:
                host_buf = self._copy_d2h(src_buf, length)
                copied_segments.append((key, offset, host_buf, length))
                total_bytes += int(length)
            if self._sync_d2h is not None:
                self._sync_d2h()
            with self._lock:
                self._pending.discard(block_id)
                if self._closed or self._gens.get(block_id) != gen:
                    self._invalidated_inflight += 1
                    return
                if total_bytes <= 0 or total_bytes > self._budget_bytes:
                    return
                old = self._entries.pop(block_id, None)
                if old is not None:
                    self._bytes -= old['bytes']
                self._evict_to_fit(total_bytes)
                self._entries[block_id] = dict(
                    hash=block_hash,
                    pages={k: set(v) for k, v in required_pages.items()},
                    segments=copied_segments,
                    bytes=total_bytes,
                )
                self._bytes += total_bytes
                self._mirrored_total += 1
        except Exception:  # noqa: BLE001
            with self._lock:
                self._pending.discard(block_id)

    def invalidate(self, block_ids) -> list[int]:
        """Drop host copies and cancel any in-flight copies for block_ids."""
        dropped = []
        with self._lock:
            for block_id in block_ids:
                self._gens[block_id] = self._gens.get(block_id, 0) + 1
                was_pending = block_id in self._pending
                self._pending.discard(block_id)
                old = self._entries.pop(block_id, None)
                if old is not None:
                    self._bytes -= old['bytes']
                if was_pending or old is not None:
                    dropped.append(block_id)
        return dropped

    def mirrored_blocks(self) -> dict:
        """Snapshot {block_id: block_hash} of cleanly committed host copies."""
        with self._lock:
            return {bid: entry['hash'] for bid, entry in self._entries.items()}

    def restore_batch(self, block_hashes: dict, ensure_fn, raw_storages: dict) -> dict:
        """Restore matching blocks in one batched VMM ensure() + H2D transfer."""
        restored_bytes = 0
        restored_blocks = []
        failed_blocks = {}
        stale_blocks = []
        if not block_hashes:
            return dict(restored_bytes=0, restored_blocks=restored_blocks,
                        failed_blocks=failed_blocks, stale_blocks=stale_blocks)

        items = (list(block_hashes.items())
                 if isinstance(block_hashes, dict) else list(block_hashes))
        matched = []
        with self._lock:
            for block_id, expected_hash in items:
                entry = self._entries.get(block_id)
                if entry is None:
                    continue
                if entry['hash'] != expected_hash:
                    self._entries.pop(block_id, None)
                    self._bytes -= entry['bytes']
                    stale_blocks.append(block_id)
                    continue
                self._entries.move_to_end(block_id)
                matched.append((block_id, entry))

        if not matched:
            return dict(restored_bytes=0, restored_blocks=restored_blocks,
                        failed_blocks=failed_blocks, stale_blocks=stale_blocks)

        wanted = {key: set() for key in raw_storages}
        for _block_id, entry in matched:
            for key, offsets in entry['pages'].items():
                wanted.setdefault(key, set()).update(offsets)

        try:
            ensure_fn(wanted)
        except Exception as error:  # noqa: BLE001
            err_text = repr(error)[:120]
            for block_id, _entry in matched:
                failed_blocks[block_id] = err_text
            return dict(restored_bytes=0, restored_blocks=restored_blocks,
                        failed_blocks=failed_blocks, stale_blocks=stale_blocks)

        for _block_id, entry in matched:
            for key, offset, host_buf, length in entry['segments']:
                self._copy_h2d(raw_storages[key], offset, host_buf, length)
        if self._sync_h2d is not None:
            self._sync_h2d()

        with self._lock:
            for block_id, entry in matched:
                current = self._entries.get(block_id)
                if current is entry:
                    self._entries.pop(block_id, None)
                    self._bytes -= entry['bytes']
                    restored_bytes += entry['bytes']
                    restored_blocks.append(block_id)
                    self._restored_total += 1
        return dict(restored_bytes=restored_bytes,
                    restored_blocks=restored_blocks,
                    failed_blocks=failed_blocks,
                    stale_blocks=stale_blocks)


class HashHostOffloadManager(_BaseHostOffloadManager):
    """Content-addressed Host L2 KV store keyed by block_hash, decoupled from block_id."""

    def __init__(self, budget_bytes: int, **kwargs):
        self._inflight_gens: dict[int, int] = {}
        self._inflight_by_bid: dict[int, set] = {}
        super().__init__(budget_bytes, thread_name='kvcached-host-l2', **kwargs)

    def enqueue_mirror(self, block_specs: list) -> int:
        """Schedule async D2H for [(src_block_id, group_id, block_hash, segments)]."""
        if not block_specs or self._budget_bytes <= 0:
            return 0
        queued = 0
        with self._lock:
            if self._closed:
                return 0
            for src_bid, group_id, block_hash, segments in block_specs:
                existing = self._entries.get(block_hash)
                if existing is not None:
                    self._entries.move_to_end(block_hash)
                    continue
                if block_hash in self._pending:
                    continue
                gen = self._inflight_gens.get(src_bid, 0) + 1
                self._inflight_gens[src_bid] = gen
                self._inflight_by_bid.setdefault(src_bid, set()).add(block_hash)
                self._pending.add(block_hash)
                self._queue.put((src_bid, gen, int(group_id), block_hash, segments))
                queued += 1
        return queued

    def _clear_pending_hash(self, src_bid: int, block_hash) -> None:
        self._pending.discard(block_hash)
        bids = self._inflight_by_bid.get(src_bid)
        if bids is not None:
            bids.discard(block_hash)
            if not bids:
                self._inflight_by_bid.pop(src_bid, None)

    def _process_item(self, item) -> None:
        src_bid, gen, group_id, block_hash, segments = item
        try:
            with self._lock:
                if (self._init_error is not None
                        or self._closed
                        or self._inflight_gens.get(src_bid) != gen):
                    self._clear_pending_hash(src_bid, block_hash)
                    if self._inflight_gens.get(src_bid) != gen:
                        self._invalidated_inflight += 1
                    return
            chunks = []
            total_bytes = 0
            for length, src_buf in segments:
                chunks.append(self._copy_d2h(src_buf, int(length)))
                total_bytes += int(length)
            if self._sync_d2h is not None:
                self._sync_d2h()
            with self._lock:
                self._clear_pending_hash(src_bid, block_hash)
                if self._closed or self._inflight_gens.get(src_bid) != gen:
                    self._invalidated_inflight += 1
                    return
                if total_bytes <= 0 or total_bytes > self._budget_bytes:
                    return
                old = self._entries.pop(block_hash, None)
                if old is not None:
                    self._bytes -= old['bytes']
                self._evict_to_fit(total_bytes)
                self._entries[block_hash] = dict(
                    group_id=group_id,
                    chunks=chunks,
                    bytes=total_bytes,
                )
                self._bytes += total_bytes
                self._mirrored_total += 1
        except Exception:  # noqa: BLE001
            with self._lock:
                self._clear_pending_hash(src_bid, block_hash)

    def cancel_inflight(self, block_ids) -> list[int]:
        """Cancel in-flight D2H copies if src_block_id is overwritten before commit.

        Committed hash entries are content-addressed and stay intact.
        """
        cancelled = []
        with self._lock:
            for src_bid in block_ids:
                bid = int(src_bid)
                self._inflight_gens[bid] = self._inflight_gens.get(bid, 0) + 1
                pending_hashes = self._inflight_by_bid.pop(bid, None)
                if pending_hashes:
                    for block_hash in pending_hashes:
                        self._pending.discard(block_hash)
                    cancelled.append(bid)
        return cancelled

    def ready_hashes(self) -> list:
        """Snapshot list of committed block_hash keys."""
        with self._lock:
            return list(self._entries.keys())

    def restore_to_blocks(self, targets: list, layout, ensure_fn, raw_storages: dict) -> dict:
        """Restore [(block_hash, group_id, dst_block_id)] into arbitrary HBM blocks."""
        restored = []
        missing = []
        failed = {}
        restored_bytes = 0
        if not targets:
            return dict(restored_bytes=0, restored=restored,
                        missing=missing, failed=failed)

        matched = []
        with self._lock:
            for block_hash, group_id, dst_bid in targets:
                entry = self._entries.get(block_hash)
                if entry is None:
                    missing.append(block_hash)
                    continue
                self._entries.move_to_end(block_hash)
                matched.append((block_hash, int(group_id), int(dst_bid), entry))

        if not matched:
            return dict(restored_bytes=0, restored=restored,
                        missing=missing, failed=failed)

        # Resolve target byte spans per (group_id, dst_block_id) and validate shape match.
        plan = []
        for block_hash, group_id, dst_bid, entry in matched:
            intervals = ordered_group_spans(layout, group_id, dst_bid)
            if (len(intervals) != len(entry['chunks'])
                    or sum(end - start for _k, start, end in intervals) != entry['bytes']):
                failed[block_hash] = 'ValueError("layout span mismatch")'
                continue
            plan.append((block_hash, group_id, dst_bid, entry, intervals))

        if not plan:
            return dict(restored_bytes=0, restored=restored,
                        missing=missing, failed=failed)

        wanted = {key: set() for key in raw_storages}
        req_pairs = [(group_id, dst_bid) for _h, group_id, dst_bid, _e, _iv in plan]
        for key, offsets in layout.pages_for(req_pairs).items():
            wanted.setdefault(key, set()).update(offsets)

        try:
            ensure_fn(wanted)
        except Exception as error:  # noqa: BLE001
            err_text = repr(error)[:120]
            for block_hash, _gid, _dst, _e, _iv in plan:
                failed[block_hash] = err_text
            return dict(restored_bytes=0, restored=restored,
                        missing=missing, failed=failed)

        for block_hash, _gid, dst_bid, entry, intervals in plan:
            for chunk, (key, start, end) in zip(entry['chunks'], intervals):
                self._copy_h2d(raw_storages[key], start, chunk, end - start)
            restored_bytes += entry['bytes']
            restored.append((block_hash, dst_bid))
        if self._sync_h2d is not None:
            self._sync_h2d()

        with self._lock:
            self._restored_total += len(restored)
        return dict(
            restored_bytes=restored_bytes,
            restored=restored,
            missing=missing,
            failed=failed,
        )
