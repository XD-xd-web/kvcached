# SPDX-License-Identifier: Apache-2.0
"""Tests for TP>1 async write-through Host KV offload and batched restore."""

import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


offload_mod = _load("native_host_offload_under_test",
                    "kvcached/integration/vllm/native_host_offload.py")
gate_mod = _load("native_gate_for_offload_test",
                 "kvcached/integration/vllm/native_gate.py")
residency_mod = _load("residency_for_offload_test",
                      "kvcached/residency.py")


class _StubScheduler:
    def schedule(self, output):
        return output


_sched_ns = dict(
    Scheduler=_StubScheduler,
    get_group_id=lambda h: (
        int.from_bytes(h[-4:], "big", signed=False)
        if isinstance(h, (bytes, bytearray)) and len(h) >= 4 else 0
    ),
    native_gate=gate_mod,
    native_value=NS(enabled=lambda: False),
    snapshot_ownership=lambda *args, **kwargs: None,
    json=json,
    math=math,
    os=os,
    time=time,
)
_sched_src = ROOT / "kvcached/integration/vllm/native_scheduler.py"
_sched_tree = ast.parse(_sched_src.read_text(encoding="utf-8"))
_sched_cls = next(
    node for node in _sched_tree.body
    if isinstance(node, ast.ClassDef) and node.name == "NativeResidencyScheduler"
)
exec(compile(ast.Module(body=[_sched_cls], type_ignores=[]),
             str(_sched_src), "exec"), _sched_ns)
Scheduler = _sched_ns["NativeResidencyScheduler"]


class AsyncHostOffloadManagerTests(unittest.TestCase):
    def test_async_mirror_lru_eviction_and_batched_restore(self):
        ensure_calls = []
        sync_calls = []
        storages = {"s0": bytearray(b"\x00" * 64)}

        def copy_d2h(src, length):
            return bytes(src[:length])

        def copy_h2d(dst, offset, host, length):
            dst[offset:offset + length] = host[:length]

        mgr = offload_mod.AsyncHostOffloadManager(
            budget_bytes=16,
            copy_d2h=copy_d2h,
            copy_h2d=copy_h2d,
            sync_fn=lambda: sync_calls.append(1),
        )
        try:
            # Mirror blocks 1, 2 (8 bytes each -> fits budget 16 bytes).
            queued = mgr.enqueue_mirror({
                1: ("h1", {"s0": {0}}, [("s0", 0, 8, b"AAAAAAAA")]),
                2: ("h2", {"s0": {16}}, [("s0", 16, 8, b"BBBBBBBB")]),
            })
            self.assertEqual(queued, 2)
            mgr.flush()
            self.assertEqual(mgr.mirrored_blocks(), {1: "h1", 2: "h2"})

            # Adding block 3 (8 bytes) evicts oldest block 1 by LRU to stay <= 16 bytes.
            mgr.enqueue_mirror({
                3: ("h3", {"s0": {32}}, [("s0", 32, 8, b"CCCCCCCC")]),
            })
            mgr.flush()
            self.assertEqual(mgr.mirrored_blocks(), {2: "h2", 3: "h3"})
            self.assertEqual(mgr.status()["evicted_total"], 1)

            # Transient ensure failure preserves both host copies intact.
            def failing_ensure(wanted):
                ensure_calls.append(("fail", wanted))
                raise RuntimeError("capacity_exhausted: full")

            res_fail = mgr.restore_batch(
                {2: "h2", 3: "h3"}, failing_ensure, storages)
            self.assertEqual(res_fail["restored_blocks"], [])
            self.assertEqual(set(res_fail["failed_blocks"]), {2, 3})
            self.assertEqual(mgr.mirrored_blocks(), {2: "h2", 3: "h3"})

            # Succeeding restore batches BOTH blocks into ONE ensure() + ONE sync_fn().
            sync_before = len(sync_calls)
            res_ok = mgr.restore_batch(
                {2: "h2", 3: "h3"},
                lambda wanted: ensure_calls.append(("ok", wanted)),
                storages,
            )
            self.assertEqual(res_ok["restored_bytes"], 16)
            self.assertEqual(set(res_ok["restored_blocks"]), {2, 3})
            self.assertEqual(len([c for c in ensure_calls if c[0] == "ok"]), 1)
            ok_wanted = [c[1] for c in ensure_calls if c[0] == "ok"][0]
            self.assertEqual(ok_wanted, {"s0": {16, 32}})
            self.assertEqual(len(sync_calls) - sync_before, 1)
            self.assertEqual(bytes(storages["s0"][16:24]), b"BBBBBBBB")
            self.assertEqual(bytes(storages["s0"][32:40]), b"CCCCCCCC")
            self.assertEqual(mgr.mirrored_blocks(), {})
        finally:
            mgr.close()

    def test_inflight_invalidation_prevents_stale_commit(self):
        started = threading.Event()
        release = threading.Event()

        def slow_d2h(src, length):
            started.set()
            release.wait(timeout=2.0)
            return bytes(src[:length])

        mgr = offload_mod.AsyncHostOffloadManager(
            budget_bytes=64,
            copy_d2h=slow_d2h,
            copy_h2d=lambda *a: None,
        )
        try:
            mgr.enqueue_mirror({
                7: ("h7", {"s0": {0}}, [("s0", 0, 8, b"OLD_KVKV")]),
            })
            self.assertTrue(started.wait(timeout=2.0))
            dropped = mgr.invalidate([7])
            self.assertEqual(dropped, [7])
            release.set()
            mgr.flush()
            self.assertEqual(mgr.mirrored_blocks(), {})
            self.assertEqual(mgr.status()["invalidated_inflight"], 1)
        finally:
            release.set()
            mgr.close()

    def test_stale_hash_on_restore_is_dropped_without_writing_device(self):
        h2d_calls = []
        mgr = offload_mod.AsyncHostOffloadManager(
            budget_bytes=64,
            copy_d2h=lambda src, n: bytes(src[:n]),
            copy_h2d=lambda *a: h2d_calls.append(a),
        )
        try:
            mgr.enqueue_mirror({5: ("old-hash", {"s0": {0}}, [("s0", 0, 4, b"ABCD")])})
            mgr.flush()
            res = mgr.restore_batch({5: "new-hash"}, lambda w: None, {"s0": bytearray(16)})
            self.assertEqual(res["stale_blocks"], [5])
            self.assertEqual(res["restored_blocks"], [])
            self.assertEqual(h2d_calls, [])
            self.assertEqual(mgr.mirrored_blocks(), {})
        finally:
            mgr.close()

    def test_thread_init_runs_on_worker_thread_and_separate_d2h_h2d_syncs(self):
        main_tid = threading.get_ident()
        events = []
        storages = {"s0": bytearray(16)}

        mgr = offload_mod.AsyncHostOffloadManager(
            budget_bytes=64,
            thread_init=lambda: events.append(("init", threading.get_ident())),
            copy_d2h=lambda src, n: (
                events.append(("d2h", threading.get_ident())), bytes(src[:n]))[1],
            copy_h2d=lambda dst, off, host, n: dst.__setitem__(
                slice(off, off + n), host[:n]),
            sync_d2h=lambda: events.append(("sync_d2h", threading.get_ident())),
            sync_h2d=lambda: events.append(("sync_h2d", threading.get_ident())),
        )
        try:
            mgr.enqueue_mirror({1: ("h1", {"s0": {0}}, [("s0", 0, 4, b"WXYZ")])})
            mgr.flush()
            self.assertEqual([e[0] for e in events], ["init", "d2h", "sync_d2h"])
            worker_tid = events[0][1]
            self.assertNotEqual(worker_tid, main_tid)
            self.assertEqual(events[1][1], worker_tid)
            self.assertEqual(events[2][1], worker_tid)

            res = mgr.restore_batch({1: "h1"}, lambda w: None, storages)
            self.assertEqual(res["restored_blocks"], [1])
            self.assertEqual(events[-1], ("sync_h2d", main_tid))
        finally:
            mgr.close()

        # Failing thread_init fails closed without ever running copy_d2h.
        called = []
        bad_mgr = offload_mod.AsyncHostOffloadManager(
            budget_bytes=64,
            thread_init=lambda: (_ for _ in ()).throw(RuntimeError("acl set_device failed")),
            copy_d2h=lambda src, n: called.append(n) or b"",
        )
        try:
            bad_mgr.enqueue_mirror({1: ("h1", {"s0": {0}}, [("s0", 0, 4, b"WXYZ")])})
            bad_mgr.flush()
            self.assertEqual(called, [])
            self.assertEqual(bad_mgr.mirrored_blocks(), {})
            self.assertIn("acl set_device failed", bad_mgr.status()["init_error"])
        finally:
            bad_mgr.close()


class SchedulerTpHostOffloadTests(unittest.TestCase):
    def _scheduler(self):
        blocks = [
            NS(block_id=i, is_null=(i == 0), ref_cnt=(1 if i == 0 else 0),
               block_hash=(f"h{i}" if i in (1, 2, 3) else None),
               prev_free_block=None, next_free_block=None)
            for i in range(6)
        ]
        value = object.__new__(Scheduler)
        value._tp_host_backed = {}
        value._tp_host_offload = True
        value._reuse_mapped_enabled = False
        value._page_locality = None
        value._prefix_value = None
        value._restore_gate = False
        value._ownership_encoder = None
        value._native_admission = None
        value._dynamic_seqs = False
        value._sleep_burst = False
        value._kvcached_epoch = 0
        value._last_step_was_idle = False
        value._shrink_preempted_this_step = False
        value._shrink_needs_preempt_gen = None
        value._shrink_preempt_gen = None
        value._shrink_preempt_rounds = 0
        value._gate_probe_epochs = 16
        value._gate_pressure = False
        value._gate_peer_release = False
        value._gate_headroom_bytes = None
        value._gate_budget_bytes = None
        value._gate_last_probe_ts = 0.0
        value._gate_new_req_probe_s = 0.5
        value.vllm_config = None
        value.cache_config = NS(kv_cache_memory_bytes=6000)
        value.kv_cache_manager = NS(coordinator=NS(
            single_type_managers=(),
            block_pool=NS(
                blocks=blocks,
                num_gpu_blocks=6,
                _reuse_watchers={},
                cached_block_hashes_by_block={},
                free_block_queue=NS(get_all_free_blocks=lambda: blocks[1:]),
            ),
        ))
        return value, blocks

    def test_mirror_intersection_lossless_shrink_and_batched_restore_fallback(self):
        value, blocks = self._scheduler()
        calls = []
        shrink_reclaim_excluded = []

        def rpc(method, kwargs=None):
            action = kwargs["action"]
            calls.append(kwargs)
            if action == "offload_mirror":
                # Rank 0 finished 1 & 2, Rank 1 finished only 2 -> intersection is {2}.
                return [
                    dict(rank=0, ok=True, queued=3, mirrored_blocks=[[1, "h1"], [2, "h2"]]),
                    dict(rank=1, ok=True, queued=3, mirrored_blocks=[[2, "h2"]]),
                ]
            if action == "status":
                return [dict(rank=r, ok=True, mapped_bytes=4000, free_bytes=1000)
                        for r in range(2)]
            if action == "reclaim_excluding":
                excluded = list(kwargs.get("block_ids") or ())
                if excluded == [2]:
                    shrink_reclaim_excluded.append(excluded)
                    return [dict(rank=r, ok=True, reclaimed=1000,
                                 mapped_bytes=2000, free_bytes=3000)
                            for r in range(2)]
                return [dict(rank=r, ok=True, reclaimed=0,
                             mapped_bytes=4000, free_bytes=1000)
                        for r in range(2)]
            if action == "offload_restore":
                return [
                    dict(rank=0, ok=True, restored_bytes=1000,
                         restored_blocks=[2], failed_blocks={}, stale_blocks=[]),
                    dict(rank=1, ok=True, restored_bytes=0,
                         restored_blocks=[], failed_blocks={2: "capacity_exhausted"},
                         stale_blocks=[]),
                ]
            if action == "offload_drop":
                return [dict(rank=r, ok=True, dropped=list(kwargs.get("block_ids") or ()))
                        for r in range(2)]
            return [dict(rank=r, ok=True) for r in range(2)]

        value._gate_rpc = rpc
        evicted = []
        value._evict_cold_prefixes = lambda limit: evicted.append(limit) or []

        with patch.dict(os.environ, {"KVCACHED_NATIVE_ASYNC_HOST_OFFLOAD": "1"}):
            # 1) Mirror intersection keeps only block 2 mirrored on all ranks.
            value._async_mirror_warm_prefixes(limit=8)
            self.assertEqual(value._tp_host_backed, {2: "h2"})

            # 2) Shrink losslessly reclaims block 2 WITHOUT calling _evict_cold_prefixes.
            acks = []
            with patch.object(gate_mod, "ack_shrink",
                              side_effect=lambda g, m, f=None: acks.append((g, m, f))):
                value._apply_shrink_rpc({"generation": 11, "bytes": 2000})
            self.assertEqual(shrink_reclaim_excluded, [[2]])
            self.assertEqual(evicted, [])
            self.assertEqual(blocks[2].block_hash, "h2")
            self.assertEqual(acks, [(11, 2000, 3000)])

            # 3) Prefix hit on block 2 triggers batched restore in schedule();
            # Rank 1 transient failure triggers maintenance + 1 retry, then offload_drop cleanup.
            blocks[2].ref_cnt = 1
            value._maintain_pressure_rpc = lambda: calls.append({"action": "maintain_retry"})
            out = value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                                    new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertTrue(hasattr(out, "kvcached_ownership"))
            restore_actions = [c["action"] for c in calls]
            self.assertEqual(restore_actions.count("offload_restore"), 2)
            self.assertIn("maintain_retry", restore_actions)
            self.assertIn("offload_drop", restore_actions)
            self.assertEqual(value._tp_host_backed, {})


class HashHostOffloadManagerTests(unittest.TestCase):
    def _hybrid_layout(self):
        # Group 0 (attention): two spans in 'attn' storage; Group 1 (Mamba): 'attn' + 'state' storage.
        return residency_mod.Layout(
            [residency_mod.Storage("attn", 128, 32),
             residency_mod.Storage("state", 64, 16)],
            [
                residency_mod.BlockSpan("attn", 0, 0, 8, 8, 8),
                residency_mod.BlockSpan("attn", 1, 64, 8, 6, 8),
                residency_mod.BlockSpan("state", 1, 0, 8, 6, 8),
            ],
        )

    def test_content_addressed_hybrid_offset_translation_and_write_through_persistence(self):
        layout = self._hybrid_layout()
        storages = {"attn": bytearray(b"\x00" * 128), "state": bytearray(b"\x00" * 64)}
        # Populate src block 1 (group 0) and src block 2 (group 1) with distinct byte patterns.
        src_g0 = [(end - start, v) for (_k, start, end), v in zip(
            offload_mod.ordered_group_spans(layout, 0, 1), [b"ATTN_B1!"])]
        src_g1 = [(end - start, v) for (_k, start, end), v in zip(
            offload_mod.ordered_group_spans(layout, 1, 2), [b"MAMBA1", b"STATE2"])]

        ensure_calls = []
        sync_h2d_calls = []

        mgr = offload_mod.HashHostOffloadManager(
            budget_bytes=20,  # Holds g0 (8B) + g1 (12B) = 20B; next entry evicts oldest by LRU.
            copy_d2h=lambda src, n: bytes(src[:n]),
            copy_h2d=lambda dst, off, host, n: dst.__setitem__(
                slice(off, off + n), host[:n]),
            sync_h2d=lambda: sync_h2d_calls.append(1),
        )
        try:
            queued = mgr.enqueue_mirror([
                (1, 0, b"hash-g0", src_g0),
                (2, 1, b"hash-g1", src_g1),
            ])
            self.assertEqual(queued, 2)
            mgr.flush()
            self.assertEqual(set(mgr.ready_hashes()), {b"hash-g0", b"hash-g1"})

            # Reusing/cancelling src_block_id 1 or 2 NEVER deletes committed hashes!
            self.assertEqual(mgr.cancel_inflight([1, 2]), [])
            self.assertEqual(set(mgr.ready_hashes()), {b"hash-g0", b"hash-g1"})

            # Restore into completely DIFFERENT dst_block_ids (5 for group 0, 6 for group 1).
            res = mgr.restore_to_blocks(
                [(b"hash-g0", 0, 5), (b"hash-g1", 1, 6), (b"missing-k", 0, 7)],
                layout,
                lambda wanted: ensure_calls.append(wanted),
                storages,
            )
            self.assertEqual(res["restored"], [(b"hash-g0", 5), (b"hash-g1", 6)])
            self.assertEqual(res["missing"], [b"missing-k"])
            self.assertEqual(res["failed"], {})
            self.assertEqual(res["restored_bytes"], 20)
            self.assertEqual(len(ensure_calls), 1)
            self.assertEqual(len(sync_h2d_calls), 1)

            # Verify exact byte offsets for dst block 5 (group 0 -> attn[40:48])
            # and dst block 6 (group 1 -> attn[112:118], state[48:54]).
            self.assertEqual(bytes(storages["attn"][40:48]), b"ATTN_B1!")
            self.assertEqual(bytes(storages["attn"][112:118]), b"MAMBA1")
            self.assertEqual(bytes(storages["state"][48:54]), b"STATE2")

            # Write-through persistence: both hashes remain in Host L2 after restore!
            self.assertEqual(set(mgr.ready_hashes()), {b"hash-g0", b"hash-g1"})

            # LRU eviction when inserting hash-extra (8B): hash-g0 was accessed first
            # on restore, Wait: g0 then g1 were touched MRU -> oldest is hash-g0!
            mgr.enqueue_mirror([(3, 0, b"hash-extra", [(8, b"NEWBLOCK")])])
            mgr.flush()
            self.assertEqual(set(mgr.ready_hashes()), {b"hash-g1", b"hash-extra"})
            self.assertEqual(mgr.status()["evicted_total"], 1)

            # Transient ensure failure keeps entries intact.
            def fail_ensure(w):
                raise RuntimeError("capacity_exhausted: tight")
            res_fail = mgr.restore_to_blocks(
                [(b"hash-g1", 1, 4)], layout, fail_ensure, storages)
            self.assertEqual(res_fail["restored"], [])
            self.assertIn(b"hash-g1", res_fail["failed"])
            self.assertIn(b"hash-g1", mgr.ready_hashes())
        finally:
            mgr.close()

    def test_inflight_src_block_reuse_cancels_before_commit(self):
        started = threading.Event()
        release = threading.Event()

        def slow_d2h(src, n):
            started.set()
            release.wait(timeout=2.0)
            return bytes(src[:n])

        mgr = offload_mod.HashHostOffloadManager(
            budget_bytes=64, copy_d2h=slow_d2h, copy_h2d=lambda *a: None)
        try:
            mgr.enqueue_mirror([(4, 0, b"hash-inflight", [(4, b"LIVE")])])
            self.assertTrue(started.wait(timeout=2.0))
            self.assertEqual(mgr.cancel_inflight([4]), [4])
            release.set()
            mgr.flush()
            self.assertEqual(mgr.ready_hashes(), [])
            self.assertEqual(mgr.status()["invalidated_inflight"], 1)
        finally:
            release.set()
            mgr.close()


class SchedulerHostL2Tests(unittest.TestCase):
    def _make_scheduler(self, *, num_blocks=40):
        blocks = [
            NS(block_id=i, is_null=(i == 0), ref_cnt=(1 if i == 0 else 0),
               block_hash=None, prev_free_block=None, next_free_block=None)
            for i in range(num_blocks)
        ]
        free_list = list(blocks[1:])
        cached_map = {}

        class FakeHashMap:
            def insert(self, key, blk):
                cached_map[key] = blk

            def pop(self, key, bid):
                blk = cached_map.get(key)
                if blk is not None and blk.block_id == bid:
                    cached_map.pop(key, None)

        class FakeFreeQueue:
            @property
            def num_free_blocks(self):
                return len(free_list)

            def get_all_free_blocks(self):
                return list(free_list)

            def popleft_n(self, n):
                picked, free_list[:] = free_list[:n], free_list[n:]
                return picked

            def append_n(self, items):
                free_list.extend(items)

        pool = NS(
            blocks=blocks,
            num_gpu_blocks=num_blocks,
            free_block_queue=FakeFreeQueue(),
            cached_block_hashes_by_block={},
            cached_block_hash_to_block=FakeHashMap(),
            _reuse_watchers={},
        )

        def insert_block_hash(key, blk, num_tokens=None):
            blk.block_hash = key
            cached_map[key] = blk

        def maybe_evict(blk):
            old = blk.block_hash
            blk.block_hash = None
            if old is not None:
                cached_map.pop(old, None)
            return old is not None

        pool._insert_block_hash = insert_block_hash
        pool._maybe_evict_cached_block = maybe_evict
        pool.get_cached_block = (
            lambda bh, gids: None
            if any(Scheduler._make_l2_key(bh, g) not in cached_map for g in gids)
            else [cached_map[Scheduler._make_l2_key(bh, g)] for g in gids]
        )

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_HOST_L2": "1",
            "KVCACHED_NATIVE_RESTORE_GATE": "0",
            "KVCACHED_NATIVE_DYNAMIC_SEQS": "0",
        }):
            value = object.__new__(Scheduler)
            value.kv_cache_manager = NS(coordinator=NS(
                single_type_managers=(), block_pool=pool))
            value.cache_config = NS(kv_cache_memory_bytes=40_000)
            value.vllm_config = None
            value._kvcached_epoch = 0
            value._page_locality = None
            value._prefix_value = None
            value._restore_gate = False
            value._ownership_encoder = None
            value._native_admission = None
            value._dynamic_seqs = False
            value._sleep_burst = False
            value._reuse_mapped_enabled = False
            value._last_step_was_idle = False
            value._shrink_preempted_this_step = False
            value._shrink_needs_preempt_gen = None
            value._shrink_preempt_gen = None
            value._shrink_preempt_rounds = 0
            value._gate_probe_epochs = 16
            value._gate_pressure = False
            value._gate_peer_release = False
            value._gate_headroom_bytes = None
            value._gate_budget_bytes = None
            value._gate_last_probe_ts = 0.0
            value._gate_new_req_probe_s = 0.5
            value._tp_host_backed = {}
            value._tp_host_offload = False
            value._tp_l2_enabled = True
            value._tp_l2_hashes = set()
            value._tp_l2_inflight = {}
            value._pending_l2_restores = {}
            value._tp_l2_stats = dict(
                mirror_calls=0, queued=0, hits=0, restored_blocks=0,
                restored_bytes=0, discarded_untouched=0, failed=0,
                cancelled_inflight=0, host_bytes=0,
            )

            # Wrap get_cached_block identically to __init__.
            original = pool.get_cached_block
            def tracked(bh, gids):
                blks = original(bh, gids)
                if blks is None and value._tp_l2_enabled and value._tp_l2_hashes:
                    blks = value._materialize_l2_hit(bh, gids)
                return blks
            pool.get_cached_block = tracked
        return value, pool, free_list, cached_map

    def test_materialize_batched_restore_untouched_cleanup_and_guards(self):
        value, pool, free_list, cached_map = self._make_scheduler(num_blocks=40)
        k0_g0 = Scheduler._make_l2_key(b"reqA", 0)
        k0_g1 = Scheduler._make_l2_key(b"reqA", 1)
        k_miss_g0 = Scheduler._make_l2_key(b"reqB", 0)
        k_miss_g1 = Scheduler._make_l2_key(b"reqB", 1)
        value._tp_l2_hashes = {k0_g0, k0_g1, k_miss_g0, k_miss_g1}

        restore_calls = []
        fail_next = [False]

        def rpc(method, kwargs=None):
            action = kwargs["action"]
            if action == "l2_restore":
                restore_calls.append(list(kwargs["targets"]))
                if fail_next[0]:
                    return [
                        dict(rank=0, ok=True, restored_bytes=0,
                             restored=[], missing=[k_miss_g0], failed={}),
                        dict(rank=1, ok=True, restored_bytes=0,
                             restored=[], missing=[], failed={}),
                    ]
                return [
                    dict(rank=0, ok=True, restored_bytes=2000,
                         restored=[(k0_g0, 1), (k0_g1, 2)],
                         missing=[], failed={}),
                    dict(rank=1, ok=True, restored_bytes=2000,
                         restored=[(k0_g0, 1), (k0_g1, 2)],
                         missing=[], failed={}),
                ]
            return [dict(rank=r, ok=True) for r in range(2)]

        value._gate_rpc = rpc

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_HOST_L2": "1",
            "KVCACHED_NATIVE_HOST_L2_MIN_FREE_BLOCKS": "4",
            "KVCACHED_NATIVE_HOST_L2_MAX_RESTORE_PER_STEP": "4",
        }):
            # 1) Materialize reqA (touched) + reqB (left untouched/deferred) in one step.
            hit_a = pool.get_cached_block(b"reqA", [0, 1])
            self.assertEqual([b.block_id for b in hit_a], [1, 2])
            for b in hit_a:
                b.ref_cnt = 1  # Scheduled and touched by request!

            hit_b = pool.get_cached_block(b"reqB", [0, 1])
            self.assertEqual([b.block_id for b in hit_b], [3, 4])
            # hit_b stays ref_cnt == 0 (e.g. deferred waiting request).

            # Guard: max_per_step=4 prevents a 5th/6th materialized block in same step.
            value._tp_l2_hashes.add(Scheduler._make_l2_key(b"reqC", 0))
            self.assertIsNone(pool.get_cached_block(b"reqC", [0]))

            # Schedule flushes touched (hit_a) in ONE batched RPC; the deferred
            # hit_b placeholders persist across steps with their hashes intact.
            value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                              new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(len(restore_calls), 1)
            self.assertEqual(restore_calls[0], [(k0_g0, 0, 1), (k0_g1, 1, 2)])
            self.assertIsNotNone(pool.blocks[3].block_hash)
            self.assertIn(3, value._pending_l2_restores)
            self.assertIn(4, value._pending_l2_restores)
            self.assertEqual(value._tp_l2_stats["discarded_untouched"], 0)
            self.assertEqual(value._tp_l2_stats["restored_blocks"], 2)

            # 2) The deferred request is finally scheduled: its placeholder is
            # restored now. A missing host key evicts the placeholder hash.
            fail_next[0] = True
            hit_miss = pool.get_cached_block(b"reqB", [0])
            hit_miss[0].ref_cnt = 1
            value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                              new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(restore_calls[1], [(k_miss_g0, 0, 3)])
            self.assertNotIn(k_miss_g0, value._tp_l2_hashes)
            self.assertIsNone(pool.blocks[3].block_hash)
            self.assertNotIn(3, value._pending_l2_restores)
            self.assertEqual(value._tp_l2_stats["failed"], 1)

            # 3) Guard: min_free_blocks prevents materialization when HBM free queue is low.
            free_list[:] = free_list[:4]  # len == 4 < 1 + min_free(4)
            self.assertIsNone(pool.get_cached_block(b"reqC", [0]))

    def test_l2_mirror_intersects_ranks_and_cancels_overwritten_inflight(self):
        value, pool, free_list, _ = self._make_scheduler(num_blocks=10)
        k1 = Scheduler._make_l2_key(b"k1", 0)
        k2 = Scheduler._make_l2_key(b"k2", 1)
        pool.blocks[2].block_hash = k1
        pool.blocks[3].block_hash = k2
        calls = []

        def rpc(method, kwargs=None):
            action = kwargs["action"]
            calls.append(kwargs)
            if action == "l2_mirror":
                # Only k1 is ready on both ranks; k2 is still in-flight on rank 1.
                return [
                    dict(rank=0, ok=True, queued=2, ready_hashes=[k1, k2], host_bytes=1024),
                    dict(rank=1, ok=True, queued=2, ready_hashes=[k1], host_bytes=1024),
                ]
            return [dict(rank=r, ok=True, cancelled=kwargs.get("block_ids", []))
                    for r in range(2)]

        value._gate_rpc = rpc
        with patch.dict(os.environ, {"KVCACHED_NATIVE_HOST_L2": "1"}):
            queued = value._l2_mirror_warm_prefixes(limit=8)
            self.assertEqual(queued, 4)
            self.assertEqual(value._tp_l2_hashes, {k1})
            # k2 stayed in-flight keyed by src_bid=3.
            self.assertEqual(value._tp_l2_inflight, {3: k2})

            # Overwrite block 3 (e.g. reallocated to a new prefix) -> next schedule cancels inflight.
            pool.blocks[3].block_hash = None
            value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                              new_block_ids_to_zero=(), kv_cache_block_copies=()))
            cancel_calls = [c for c in calls if c["action"] == "l2_cancel_inflight"]
            self.assertEqual(len(cancel_calls), 1)
            self.assertEqual(cancel_calls[0]["block_ids"], [3])
            self.assertEqual(value._tp_l2_inflight, {})


if __name__ == "__main__":
    unittest.main()
