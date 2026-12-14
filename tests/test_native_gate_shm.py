# SPDX-License-Identifier: Apache-2.0
"""Tests for zero-IPC shared-memory TP>1 gate telemetry."""

import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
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


shm_mod = _load("native_gate_shm_under_test",
                "kvcached/integration/vllm/native_gate_shm.py")
gate_mod = _load("native_gate_for_shm_test",
                 "kvcached/integration/vllm/native_gate.py")


class _StubScheduler:
    def schedule(self, output):
        return output


_sched_ns = dict(
    Scheduler=_StubScheduler,
    get_group_id=lambda *args, **kwargs: 0,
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


class GateTelemetryShmTests(unittest.TestCase):
    def test_seqlock_roundtrip_none_sentinels_and_missing_or_stale_ranks(self):
        clock = [1_000_000_000_000]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate_shm.bin"
            writer0 = shm_mod.GateTelemetryShm(path, 2, clock_ns=lambda: clock[0])
            writer1 = shm_mod.GateTelemetryShm(path, 2, clock_ns=lambda: clock[0])
            reader = shm_mod.GateTelemetryShm(path, 2, clock_ns=lambda: clock[0])
            try:
                # Only rank 0 written -> incomplete -> None.
                writer0.write_rank(0, dict(
                    ok=True, pressure=False, peer_release_pending=True,
                    mapped_bytes=10 << 30, free_bytes=None,
                    total_bytes=96 << 30, active_physical_bytes=None,
                    non_kv_bytes=20 << 30, budget_bytes=40 << 30,
                    charged_bytes=30 << 30,
                ))
                self.assertIsNone(reader.read_all(max_age_s=2.0))

                # Rank 1 written -> both complete, None sentinels preserved.
                writer1.write_rank(1, dict(
                    ok=True, pressure=True, peer_release_pending=False,
                    mapped_bytes=12 << 30, free_bytes=15 << 30,
                    total_bytes=96 << 30, active_physical_bytes=8 << 30,
                    non_kv_bytes=21 << 30, budget_bytes=40 << 30,
                    charged_bytes=35 << 30,
                ))
                rows = reader.read_all(max_age_s=2.0)
                self.assertIsNotNone(rows)
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["mapped_bytes"], 10 << 30)
                self.assertIsNone(rows[0]["free_bytes"])
                self.assertIsNone(rows[0]["active_physical_bytes"])
                self.assertTrue(rows[0]["peer_release_pending"])
                self.assertFalse(rows[0]["pressure"])
                self.assertTrue(rows[1]["pressure"])
                self.assertEqual(rows[1]["active_physical_bytes"], 8 << 30)

                # Simulate torn seqlock write on rank 0 -> read_all fails closed (None).
                shm_mod._SEQ_STRUCT.pack_into(writer0._mm, 0, 999)  # odd seq
                self.assertIsNone(reader.read_all(max_age_s=2.0))

                # Rewrite valid rank 0, advance clock past max_age_s -> stale -> None.
                writer0.write_rank(0, dict(
                    ok=True, pressure=False, peer_release_pending=False,
                    mapped_bytes=10 << 30, free_bytes=20 << 30,
                    total_bytes=96 << 30, active_physical_bytes=6 << 30,
                    non_kv_bytes=20 << 30, budget_bytes=40 << 30,
                    charged_bytes=30 << 30,
                ))
                clock[0] += 3_000_000_000  # +3s > max_age_s=2.0s
                self.assertIsNone(reader.read_all(max_age_s=2.0))
            finally:
                writer0.close()
                writer1.close()
                reader.close()

    def test_scheduler_uses_shm_with_zero_rpc_and_falls_back_when_stale(self):
        clock = [5_000_000_000_000]
        with tempfile.TemporaryDirectory() as tmp:
            shm_path = str(Path(tmp) / "tp2_shm.bin")
            worker_shm = shm_mod.GateTelemetryShm(shm_path, 2, clock_ns=lambda: clock[0])
            sched_shm = shm_mod.GateTelemetryShm(shm_path, 2, clock_ns=lambda: clock[0])
            rpc_calls = []

            def rpc(method, kwargs=None):
                rpc_calls.append(kwargs["action"])
                return [
                    dict(rank=r, ok=True, pressure=False, peer_release_pending=False,
                         total_bytes=100_000, non_kv_bytes=20_000, mapped_bytes=15_000,
                         active_physical_bytes=8_000, free_bytes=40_000,
                         budget_bytes=50_000, charged_bytes=20_000)
                    for r in range(2)
                ]

            value = object.__new__(Scheduler)
            value._gate_rpc = rpc
            value._gate_shm = sched_shm
            value._gate_pressure = False
            value._gate_peer_release = False
            value._gate_total_bytes = 100_000
            value._gate_non_kv_bytes = 20_000
            value._gate_mapped_bytes = 10_000
            value._gate_active_physical_bytes = 20_000
            value._gate_free_bytes = 10_000
            value._gate_headroom_bytes = None
            value._gate_budget_bytes = None
            value._gate_telemetry_ts = 0.0
            value._valve_probe_attempt_ts = 0.0
            value._valve_poll_s = 0.25
            value._valve_refreshes = 0
            value._valve_refresh_failures = 0
            value._reuse_mapped_enabled = False
            value._wake_reserve_bytes = 20_000
            value._budget_margin_bytes = 1_000
            value._sleep_burst = False
            value._dynamic_seqs = True
            value.vllm_config = NS(parallel_config=NS(world_size=2))
            value.cache_config = NS(kv_cache_memory_bytes=50_000)
            value.kv_cache_manager = NS(coordinator=NS(
                block_pool=NS(num_gpu_blocks=50, get_num_free_blocks=lambda: 50)))
            value.waiting = ["req-1"]

            try:
                for rank in range(2):
                    worker_shm.write_rank(rank, dict(
                        ok=True, pressure=(rank == 1), peer_release_pending=False,
                        total_bytes=100_000, non_kv_bytes=20_000, mapped_bytes=12_000,
                        active_physical_bytes=4_000, free_bytes=30_000 + rank * 1000,
                        budget_bytes=50_000, charged_bytes=25_000,
                    ))

                with patch.dict(os.environ, {
                    "KVCACHED_NATIVE_SHM_TELEMETRY": "1",
                    "KVCACHED_NATIVE_ADMIT_VALVE": "1",
                    "KVCACHED_NATIVE_SHM_MAX_AGE_S": "2.0",
                }):
                    # 1) _gate_status reads SHM directly with 0 RPC calls.
                    value._gate_status()
                    self.assertEqual(rpc_calls, [])
                    self.assertTrue(value._gate_pressure)
                    self.assertEqual(value._gate_active_physical_bytes, 4_000)
                    self.assertEqual(value._gate_free_bytes, 30_000)
                    self.assertEqual(value._shm_status_hits, 1)

                    # 2) _refresh_blocked_valve uses SHM when valve looks blocked, 0 RPC calls.
                    value._gate_active_physical_bytes = 55_000  # >= (100k - 20k - 20k - 1k) * 0.85
                    self.assertTrue(value._admit_valve_blocked(0.85))
                    value._gate_telemetry_ts = 0.0
                    value._valve_probe_attempt_ts = 0.0
                    value._refresh_blocked_valve()
                    self.assertEqual(rpc_calls, [])
                    self.assertEqual(value._gate_active_physical_bytes, 4_000)
                    self.assertEqual(value._valve_refreshes, 1)

                    # 3) Make SHM stale -> seamlessly falls back to collective RPC.
                    clock[0] += 5_000_000_000
                    value._gate_status()
                    self.assertEqual(rpc_calls, ["status"])
                    self.assertEqual(value._gate_mapped_bytes, 15_000)
                    self.assertFalse(value._gate_pressure)
            finally:
                worker_shm.close()
                sched_shm.close()


if __name__ == "__main__":
    unittest.main()
