# SPDX-License-Identifier: Apache-2.0
"""Gate registration and scheduling decisions without vLLM or a device.

These pin three failure modes found in review of the elastic gate: a gate
registered before the owner table exists, cold prefixes evicted before any rank
reports pressure, and a busy heartbeat that stops probing once a sample came
back low.
"""

import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import time
import unittest

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


gate = load("native_gate_under_test", "kvcached/integration/vllm/native_gate.py")


class StubScheduler:
    def schedule(self, output):
        return output

    def update_from_output(self, *args, **kwargs):
        return {}

    def finish_requests(self, *args, **kwargs):
        return None


namespace = dict(
    Scheduler=StubScheduler,
    get_group_id=lambda *args, **kwargs: 0,
    native_gate=gate,
    native_value=NS(enabled=lambda: False),
    snapshot_ownership=lambda *args, **kwargs: None,
    json=json,
    math=math,
    os=os,
    time=time,
)
source = ROOT / "kvcached/integration/vllm/native_scheduler.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef)
             and node.name == "NativeResidencyScheduler")
exec(compile(ast.Module(body=[klass], type_ignores=[]), str(source), "exec"),
     namespace)
Scheduler = namespace["NativeResidencyScheduler"]


class FakeOwners:
    def __init__(self, pages):
        self.pages = pages

    def required_pages(self):
        return self.pages


class FakeArena:
    def __init__(self, budget=100, charged=100):
        self.budget, self.charged = budget, charged
        self.transitions = []
        self.operations = NS(
            physical_budget_state=lambda: dict(
                budget_bytes=self.budget, charged_bytes=self.charged))

    def transition(self, required):
        self.transitions.append(required)
        return dict(reclaimed_bytes=48, grown_bytes=0)


class Rpc:
    """Records actions; the same pressure answer for every rank."""

    def __init__(self, pressure, reclaimed=0, peer=False):
        self.pressure, self.reclaimed, self.peer = pressure, reclaimed, peer
        self.actions = []
        self.payloads = []

    def __call__(self, method, kwargs=None):
        action = (kwargs or {}).get('action')
        self.actions.append(action)
        self.payloads.append(kwargs)
        pressure = self.pressure() if callable(self.pressure) else self.pressure
        return [dict(rank=rank, action=action, ok=True, pressure=pressure,
                     peer_release_pending=self.peer and rank == 0,
                     reclaimed=self.reclaimed if pressure or self.peer else 0)
                for rank in range(2)]


class RegistrationTests(unittest.TestCase):
    def tearDown(self):
        gate.clear()

    def test_install_rejects_a_missing_owner_table(self):
        # The worker used to register before reshape published owners; a None
        # captured here made every idle reclaim return 0 while reporting ok.
        with self.assertRaises(ValueError):
            gate.install(FakeArena(), None)
        self.assertFalse(gate.installed())

    def test_worker_reports_peer_release_even_without_local_pressure(self):
        source = ROOT / 'kvcached/integration/vllm/ascend_generic_worker.py'
        module = ast.parse(source.read_text(encoding='utf-8'))
        method = next(node for node in ast.walk(module)
                      if isinstance(node, ast.FunctionDef)
                      and node.name == 'kvcached_native_gate')
        fake_gate = NS(installed=lambda: True, pressure=lambda: False,
                       peer_release_pending=lambda: True,
                       non_kv_bytes=lambda: 0, mapped_bytes=lambda: 1024,
                       active_physical_bytes=lambda: 512,
                       budget_state=lambda: dict(budget_bytes=4096,
                                                 charged_bytes=1024),
                       device_mem_info=lambda: (2048, 4096))
        scope = {'native_gate': fake_gate}
        exec(compile(ast.Module(body=[method], type_ignores=[]),
                     str(source), 'exec'), scope)
        row = scope['kvcached_native_gate'](
            NS(rank=0, native_arena=object()), action='status')
        self.assertTrue(row['ok'])
        self.assertFalse(row['pressure'])
        self.assertTrue(row.get('peer_release_pending'))
        self.assertEqual(row.get('active_physical_bytes'), 512)

    def test_capacity_wait_renews_release_request_until_mapping_succeeds(self):
        source = ROOT / 'kvcached/integration/vllm/ascend_generic_worker.py'
        module = ast.parse(source.read_text(encoding='utf-8'))
        method = next(node for node in ast.walk(module)
                      if isinstance(node, ast.FunctionDef)
                      and node.name == '_elastic_residency')
        clock = NS(now=0.0)
        def sleep(_seconds):
            clock.now += 1.1
        calls = []
        attempts = []
        def ensure(required):
            attempts.append(required)
            if len(attempts) < 4:
                raise RuntimeError('capacity_exhausted: peer holds pages')
            return 48
        fake_gate = NS(installed=lambda: True, wake_in_progress=lambda: False,
                       shrink_hold=lambda: False,
                       request_peer_release=lambda **kw: calls.append(kw),
                       clear_peer_release=lambda: None)
        scope = dict(native_gate=fake_gate, os=os,
                     time=NS(monotonic=lambda: clock.now, sleep=sleep),
                     is_capacity_rejection=lambda error: 'capacity_exhausted' in str(error))
        exec(compile(ast.Module(body=[method], type_ignores=[]),
                     str(source), 'exec'), scope)
        old = os.environ.get('KVCACHED_NATIVE_TORCH_FLOOR_BYTES')
        os.environ['KVCACHED_NATIVE_TORCH_FLOOR_BYTES'] = '0'
        try:
            worker = NS(native_arena=NS(ensure=ensure, transition=lambda _: None))
            result = scope['_elastic_residency'](worker, {'kv': {0}}, NS(hashes={}))
            self.assertEqual(result, 48)
            self.assertGreaterEqual(len(calls), 2)
        finally:
            if old is None:
                os.environ.pop('KVCACHED_NATIVE_TORCH_FLOOR_BYTES', None)
            else:
                os.environ['KVCACHED_NATIVE_TORCH_FLOOR_BYTES'] = old

    def test_reclaim_uses_the_installed_owner_table(self):
        arena = FakeArena()
        gate.install(arena, FakeOwners({"0": {0}}))
        self.assertTrue(gate.installed())
        self.assertEqual(gate.reclaim_idle(), 48)
        self.assertEqual(arena.transitions, [{"0": {0}}])

    def test_worker_registers_after_the_owner_table_exists(self):
        worker = ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        module = ast.parse(worker.read_text(encoding="utf-8"))
        function = next(node for node in ast.walk(module)
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "initialize_from_config")
        install = [
            node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "install"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "native_gate"
        ]
        validation = [
            node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Raise) and node.exc is not None
            and "did not materialize a validated layout" in ast.dump(node.exc)
        ]
        self.assertEqual(len(install), 1)
        self.assertTrue(validation)
        self.assertGreater(min(install), max(validation))


class HandoffArena(FakeArena):
    def __init__(self, name):
        super().__init__()
        self.instance_name = name
        self.device = "npu:0"
        self.operations = NS(current_device_pci_bus_id=lambda: "dev-test")


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        os.environ["KVCACHED_NATIVE_HANDOFF_DIR"] = self.directory
        os.environ["KVCACHED_NATIVE_HANDOFF_TTL_S"] = "30"

    def tearDown(self):
        gate.clear()
        os.environ.pop("KVCACHED_NATIVE_HANDOFF_DIR", None)
        os.environ.pop("KVCACHED_NATIVE_HANDOFF_TTL_S", None)
        os.environ.pop("KVCACHED_NATIVE_ROLE", None)
        shutil.rmtree(self.directory, ignore_errors=True)

    def install(self, name):
        gate.install(HandoffArena(name), FakeOwners({}))

    def test_peer_sees_the_request_and_the_owner_clears_it(self):
        self.install("engine-a")
        self.assertTrue(gate.request_peer_release(1024, "test"))
        # The writer never reacts to its own request.
        self.assertFalse(gate.peer_release_pending())
        self.install("engine-b")
        self.assertTrue(gate.peer_release_pending())
        self.install("engine-a")
        gate.clear_peer_release()
        self.install("engine-b")
        self.assertFalse(gate.peer_release_pending())

    def test_other_rank_of_same_role_does_not_treat_request_as_foreign(self):
        os.environ['KVCACHED_NATIVE_ROLE'] = 'vlm'
        self.install('vlm-rank-0')
        gate.request_peer_release(1024, 'capacity')
        self.install('vlm-rank-1')
        self.assertFalse(gate.peer_release_pending())
        os.environ['KVCACHED_NATIVE_ROLE'] = 'llm'
        self.install('llm-rank-1')
        self.assertTrue(gate.peer_release_pending())

    def test_shrink_request_targets_a_role_and_reports_an_ack(self):
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"
        self.install("llm")
        self.assertTrue(gate.request_shrink("llm", 1024, 11))
        payload = gate.shrink_request()
        self.assertEqual(payload["generation"], 11)
        os.environ["KVCACHED_NATIVE_ROLE"] = "vlm"
        self.install("vlm")
        self.assertIsNone(gate.shrink_request())
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"
        self.install("llm")
        gate.ack_shrink(11, 512)
        self.assertEqual(gate.shrink_ack(11), 512)
        self.assertIsNone(gate.shrink_ack(12))
        # An answered generation is not applied again on later steps.
        self.assertIsNone(gate.shrink_request())
        self.assertTrue(gate.request_shrink("llm", 1024, 12))
        self.assertEqual(gate.shrink_request()["generation"], 12)

    def test_shrink_hold_spans_the_ack_until_the_request_is_cleared(self):
        # The controller opens its wake window only after it reads the ACK, so
        # the pressure engine must hold the line in between.
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"
        self.install("llm")
        self.assertFalse(gate.shrink_hold())
        self.assertTrue(gate.request_shrink("llm", 1024, 21))
        self.assertFalse(gate.shrink_hold())     # request not answered yet
        gate.ack_shrink(21, 512, free_bytes=1)
        self.assertTrue(gate.shrink_hold())
        os.unlink(gate.shrink_path())            # cleared after the wake
        self.assertFalse(gate.shrink_hold())

    def test_wake_window_marks_growth_pause_and_expires(self):
        self.install("engine-a")
        self.assertFalse(gate.wake_in_progress())
        self.assertTrue(gate.begin_wake_window(ttl_s=30))
        self.assertTrue(gate.wake_in_progress())
        self.assertTrue(gate.end_wake_window())
        self.assertFalse(gate.wake_in_progress())
        self.assertTrue(gate.begin_wake_window(ttl_s=0.01))
        time.sleep(0.02)
        self.assertFalse(gate.wake_in_progress())

    def test_reclaim_excluding_asks_the_owners_not_the_pages(self):
        class Layout:
            groups = [0]

            def pages_for(self, pairs):
                return {"0": {0}}

        class Owners:
            layout = Layout()
            asked = None

            def required_pages(self):
                raise AssertionError("page-level subtraction must not run")

            def required_pages_excluding(self, pairs):
                Owners.asked = tuple(pairs)
                # A live block shares page 0 with the evicted one.
                return {"0": frozenset({0})}

        arena = FakeArena()
        gate.install(arena, Owners())
        self.assertEqual(gate.reclaim_excluding([3]), 48)
        self.assertEqual(Owners.asked, ((0, 3),))
        self.assertEqual(arena.transitions[-1], {"0": {0}})

    def test_bounded_reclaim_preserves_other_owners_on_an_excluded_page(self):
        calls = []
        class Owners:
            layout = NS(groups=[0, 1])
            def required_pages_excluding(self, pairs):
                calls.append(tuple(pairs))
                return {'kv': {0}, 'state': set()}
        arena = NS(reclaim_unowned=lambda required, limit:
                   calls.append((required, limit)) or 16)
        gate.install(arena, Owners())
        self.assertEqual(gate.reclaim_unowned(16, [7]), 16)
        self.assertEqual(calls, [((0, 7), (1, 7)),
                                ({'kv': {0}, 'state': set()}, 16)])

    def test_bounded_reclaim_refuses_unknown_owners(self):
        gate.clear()
        with self.assertRaisesRegex(RuntimeError, 'owner table'):
            gate.reclaim_unowned(16)

    def test_active_bytes_count_shared_pages_but_exclude_cold_prefixes(self):
        residency = load('active_page_residency', 'kvcached/residency.py')
        page = 18 << 20
        stride = 1179648
        storage = residency.Storage('0', 2 * page, page)
        owners = residency.ResidencyOwners(residency.Layout(
            [storage], [residency.BlockSpan('0', 0, 0, stride, stride, 32)]))
        owners.replace({'prefix': [(0, i) for i in range(32)],
                        'requests': [(0, 15)]})
        gate.install(NS(residency=NS(storages={'0': storage})), owners)
        self.assertEqual(gate.active_physical_bytes(), page)
        # A second block on the same page does not double the physical charge.
        owners.replace({'requests': [(0, 14), (0, 15)]})
        self.assertEqual(gate.active_physical_bytes(), page)
        done = [False]
        owners.begin_execution('kernel', [(0, 31)], lambda: done[0])
        self.assertEqual(gate.active_physical_bytes(), 2 * page)
        owners.replace({'requests': []})
        self.assertEqual(gate.active_physical_bytes(), page)
        done[0] = True
        owners.collect_completed()
        self.assertEqual(gate.active_physical_bytes(), 0)

    def test_restore_failure_keeps_the_host_copy(self):
        class Residency:
            storages = {"a": NS(page_bytes=4), "b": NS(page_bytes=4)}

        class Arena:
            residency = Residency()

            def ensure(self, wanted):
                raise ValueError("A complete storage-page snapshot is required")

        arena = Arena()
        gate.install(arena, NS(layout=NS(groups=[0]),
                               required_pages=lambda: {"a": set(), "b": set()}))
        gate._offload_blocks[7] = {"hash": "h7", "pages": [("a", 0)]}
        gate._offload_pages[("a", 0)] = (b"host", 0, 4)
        gate._offload_bytes = 4
        self.assertEqual(gate.restore_offloaded({7: "h7"}), 0)
        self.assertIn(("a", 0), gate._offload_pages)
        self.assertIn(7, gate._offload_blocks)
        self.assertEqual(gate._restore_failures.get(7), 1)

    def test_restore_sends_every_storage_and_copies_the_chunk(self):
        copied = []

        class Slice:
            def __init__(self, span):
                self.span = span

            def copy_(self, source):
                copied.append((self.span, source))

        class Tensor:
            def __getitem__(self, span):
                return Slice(span)

        class Residency:
            storages = {"a": NS(page_bytes=4), "b": NS(page_bytes=4)}

        class Arena:
            residency = Residency()
            raw = {"a": Tensor()}
            seen = None

            def ensure(self, wanted):
                Arena.seen = {key: set(pages) for key, pages in wanted.items()}
                return 4

        arena = Arena()
        gate.install(arena, NS(layout=NS(groups=[0]),
                               required_pages=lambda: {"a": set(), "b": set()}))
        gate._offload_blocks[7] = {"hash": "h7", "pages": [("a", 4)]}
        gate._offload_pages[("a", 4)] = (b"hostchunk", 2, 3)
        gate._offload_bytes = 3
        self.assertEqual(gate.restore_offloaded({7: "h7"}), 3)
        self.assertEqual(Arena.seen, {"a": {4}, "b": set()})
        self.assertEqual(copied[0][0], slice(4, 7))
        self.assertEqual(copied[0][1], b"stc")
        self.assertNotIn(7, gate._offload_blocks)
        self.assertEqual(gate._offload_bytes, 0)

    def test_expired_request_is_ignored(self):
        self.install("engine-a")
        gate.request_peer_release()
        path = gate.handoff_path()
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["ts"] -= 3600
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        self.install("engine-b")
        self.assertFalse(gate.peer_release_pending())


class ScheduleTests(unittest.TestCase):
    def scheduler(self, rpc, epoch=1, pressure=False, probes=16):
        value = object.__new__(Scheduler)
        value._native_admission = None
        value._gate_rpc = rpc
        value._gate_pressure = pressure
        value._kvcached_epoch = epoch
        value._gate_probe_epochs = probes
        value.kv_cache_manager = NS(coordinator=None)
        value.actions = []
        value._release_cold_prefix = lambda limit=None: value.actions.append("evict")
        return value

    def run_schedule(self, value, tokens):
        output = NS(total_num_scheduled_tokens=tokens)
        return value.schedule(output)

    def test_free_target_releases_only_the_deficit(self):
        # The controller names the room the peer needs; the engine converts it
        # to a mapped ceiling at the current device free.
        original_mapped = gate.mapped_bytes
        original_free = gate.device_free_bytes
        try:
            gate.mapped_bytes = lambda: 10_000
            gate.device_free_bytes = lambda: 2_000
            value = object.__new__(Scheduler)
            self.assertEqual(
                value._shrink_mapped_target({'bytes': 4, 'free_bytes': 5_000}),
                7_000)
            # Already enough room: nothing needs to be released.
            self.assertEqual(
                value._shrink_mapped_target({'bytes': 4, 'free_bytes': 1_000}),
                10_000)
            # Without a free target the mapped ceiling is used unchanged.
            self.assertEqual(value._shrink_mapped_target({'bytes': 4}), 4)
        finally:
            gate.mapped_bytes = original_mapped
            gate.device_free_bytes = original_free

    def test_idle_without_pressure_neither_evicts_nor_retires(self):
        rpc = Rpc(False)
        value = self.scheduler(rpc, epoch=3)
        self.run_schedule(value, 0)
        # Retiring on an empty step is cheap, but nothing is retired when no
        # rank reports pressure, and no prefix is sacrificed.
        self.assertEqual(rpc.actions, ["idle"])
        self.assertEqual(value.actions, [])

    def test_idle_evicts_only_after_a_rank_reports_pressure(self):
        rpc = Rpc(True, reclaimed=48)
        value = self.scheduler(rpc, epoch=3)
        self.run_schedule(value, 0)
        self.assertEqual(rpc.actions, ["idle"])
        self.assertEqual(value.actions, ["evict"])

    def test_busy_probe_surveys_pressure_even_after_a_low_sample(self):
        rpc = Rpc(True)
        value = self.scheduler(rpc, epoch=16, pressure=False)
        self.run_schedule(value, 7)
        # The old heartbeat required _gate_pressure, so this call never ran.
        self.assertEqual(rpc.actions, ["status", "maintenance"])
        self.assertEqual(value.actions, [])

    def test_busy_probe_between_periods_is_silent(self):
        rpc = Rpc(True)
        value = self.scheduler(rpc, epoch=5, pressure=False)
        self.run_schedule(value, 7)
        self.assertEqual(rpc.actions, [])
        self.assertEqual(value.actions, [])

    def test_pressure_maintenance_keeps_prefixes_when_garbage_suffices(self):
        calls = []
        def rpc(method, kwargs=None):
            calls.append(kwargs)
            return [dict(rank=rank, ok=True, reclaimed=128 << 20,
                         budget_bytes=8 << 30, charged_bytes=5 << 30)
                    for rank in range(2)]
        value = self.scheduler(rpc)
        value._evict_cold_prefixes = lambda limit: self.fail('prefix eviction')
        self.assertEqual(value._maintain_pressure_rpc(), 256 << 20)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['action'], 'maintenance')
        self.assertNotIn('block_ids', calls[0])

    def test_pressure_maintenance_uses_worst_rank_and_retires_evictions(self):
        calls, evictions = [], []
        def rpc(method, kwargs=None):
            calls.append(kwargs)
            return [dict(rank=rank, ok=True,
                         reclaimed=(512 << 20) if len(calls) > 1 else 0,
                         budget_bytes=8 << 30,
                         charged_bytes=(5 << 30) if rank == 0 or len(calls) > 1
                         else (8 << 30) - (64 << 20))
                    for rank in range(2)]
        value = self.scheduler(rpc)
        value._evict_cold_prefixes = lambda limit: evictions.append(limit) or [7]
        value._maintain_pressure_rpc()
        self.assertEqual(evictions, [64])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]['block_ids'], [7])
        self.assertEqual(calls[1]['action'], 'maintenance')

    def test_pressure_maintenance_evicts_only_the_headroom_deficit(self):
        evictions = []

        def rpc(method, kwargs=None):
            return [dict(rank=0, ok=True, reclaimed=0, budget_bytes=8 << 30,
                         charged_bytes=(8 << 30) - ((2 << 30) - 3000))]

        value = self.scheduler(rpc)
        value.kv_cache_manager = NS(
            coordinator=NS(block_pool=NS(num_gpu_blocks=100)))
        value.cache_config = NS(kv_cache_memory_bytes=100 * 1000)
        value._evict_cold_prefixes = (
            lambda limit: evictions.append(limit) or [1])
        value._maintain_pressure_rpc()
        # deficit = 3000 bytes, block = 1000 bytes -> three blocks, not 64.
        self.assertEqual(evictions[0], 3)

    def test_pressure_maintenance_is_bounded_without_physical_progress(self):
        calls = []
        def rpc(method, kwargs=None):
            calls.append(kwargs)
            return [dict(rank=rank, ok=True, reclaimed=0,
                         budget_bytes=8 << 30, charged_bytes=8 << 30)
                    for rank in range(2)]
        value = self.scheduler(rpc)
        value._evict_cold_prefixes = lambda limit: [len(calls)]
        value._maintain_pressure_rpc()
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[-1]['block_ids'], [1, 2, 3, 4])

    def test_pressure_maintenance_does_not_evict_on_unknown_rank_state(self):
        for row in [dict(ok=False), dict(ok=True)]:
            value = self.scheduler(lambda *args, **kwargs: [row])
            value._evict_cold_prefixes = lambda limit: self.fail('unknown state')
            value._maintain_pressure_rpc()

    def test_busy_probe_reports_no_pressure_without_evicting(self):
        rpc = Rpc(False)
        value = self.scheduler(rpc, epoch=32, pressure=False)
        self.run_schedule(value, 7)
        self.assertEqual(rpc.actions, ["status"])
        self.assertEqual(value.actions, [])

    def test_busy_peer_request_evicts_and_physically_reclaims_on_all_ranks(self):
        rpc = Rpc(False, reclaimed=48, peer=True)
        value = self.scheduler(rpc, epoch=16)
        limits = []
        value._evict_cold_prefixes = lambda limit: limits.append(limit) or [8, 9]
        self.run_schedule(value, 7)
        self.assertEqual(limits, [64])
        self.assertEqual(rpc.actions, ['status', 'reclaim_excluding'])
        self.assertEqual(rpc.payloads[-1]['block_ids'], [8, 9])
        self.assertEqual(value.actions, [])

    def test_idle_peer_request_reclaims_without_local_pressure(self):
        rpc = Rpc(False, reclaimed=48, peer=True)
        value = self.scheduler(rpc, epoch=3)
        limits = []
        value._evict_cold_prefixes = lambda limit: limits.append(limit) or [8]
        self.run_schedule(value, 0)
        self.assertEqual(limits, [64])
        self.assertEqual(rpc.actions, ['idle', 'reclaim_excluding'])
        self.assertEqual(rpc.payloads[-1]['block_ids'], [8])

    def test_new_request_checks_peer_without_waiting_for_periodic_probe(self):
        rpc = Rpc(False, reclaimed=48, peer=True)
        value = self.scheduler(rpc, epoch=3)
        value._evict_cold_prefixes = lambda limit: [8]
        value.schedule(NS(total_num_scheduled_tokens=1,
                          scheduled_new_reqs=[object()]))
        self.assertEqual(rpc.actions, ['status', 'reclaim_excluding'])

    def test_new_request_probe_throttled_between_consecutive_busy_steps(self):
        rpc = Rpc(False)
        value = self.scheduler(rpc, epoch=3)
        value._gate_new_req_probe_s = 0.5
        value._gate_last_probe_ts = 0.0
        value._last_step_was_idle = True
        value.schedule(NS(total_num_scheduled_tokens=1,
                          scheduled_new_reqs=[object()]))
        self.assertEqual(rpc.actions, ['status'])
        # Consecutive busy step inside the throttle window must not re-probe.
        value.schedule(NS(total_num_scheduled_tokens=1,
                          scheduled_new_reqs=[object()]))
        self.assertEqual(rpc.actions, ['status'])
        # After the throttle window elapses, a new request probes again.
        value._gate_last_probe_ts = time.monotonic() - 1.0
        value.schedule(NS(total_num_scheduled_tokens=1,
                          scheduled_new_reqs=[object()]))
        self.assertEqual(rpc.actions, ['status', 'status'])

    def test_peer_relief_retries_until_each_rank_releases_pages(self):
        for samples in [[(0, 0), (48, 48)], [(48, 0), (0, 48)]]:
            with self.subTest(samples=samples):
                calls = []

                def rpc(method, kwargs=None):
                    calls.append(kwargs['block_ids'])
                    released = samples[len(calls) - 1]
                    return [dict(rank=rank, ok=True, reclaimed=released[rank],
                                 peer_release_pending=True)
                            for rank in range(2)]

                value = self.scheduler(rpc, epoch=3)
                value._evict_cold_prefixes = lambda limit: [len(calls) + 8]
                self.assertEqual(value._relieve_peer_rpc(), 96)
                self.assertEqual(calls, [[8], [8, 9]])

    def test_peer_relief_stops_after_four_rounds_without_physical_progress(self):
        rpc = Rpc(False, peer=True)
        value = self.scheduler(rpc, epoch=3)
        value._evict_cold_prefixes = lambda limit: [len(rpc.actions) + 8]
        self.assertEqual(value._relieve_peer_rpc(), 0)
        self.assertEqual(rpc.actions, ['reclaim_excluding'] * 4)

    def test_peer_relief_stops_when_no_cold_blocks_remain(self):
        rpc = Rpc(False, peer=True)
        value = self.scheduler(rpc, epoch=3)
        value._evict_cold_prefixes = lambda limit: []
        self.assertEqual(value._relieve_peer_rpc(), 0)
        self.assertEqual(rpc.actions, ['reclaim_excluding'])

    def test_in_process_gate_retires_before_evicting(self):
        arena = FakeArena(budget=100, charged=100)
        gate.install(arena, FakeOwners({"0": {0}}))
        try:
            value = self.scheduler(None, epoch=4)
            self.run_schedule(value, 0)
            self.assertEqual(len(arena.transitions), 1)
            self.assertEqual(value.actions, ["evict"])
        finally:
            gate.clear()


class OffloadSafetyTests(unittest.TestCase):
    """An unknown live-page map must refuse the offload, not ignore it."""

    def setUp(self):
        gate._offload_pages.clear()
        gate._offload_blocks.clear()
        gate._offload_bytes = 0

    def tearDown(self):
        self.setUp()
        gate.clear()

    def test_offload_refuses_when_the_protection_map_is_unknown(self):
        class Layout:
            groups = [0]

            def pages_for(self, pairs):
                return {"0": {0}}

        class Owners:
            layout = Layout()

            def required_pages(self):
                return {"0": frozenset({0})}

            def required_pages_excluding(self, pairs):
                raise RuntimeError("owner table unavailable")

        class Arena:
            def __init__(self):
                self.offloads = []

            def offload_pages(self, pages=None, budget_bytes=None):
                self.offloads.append((pages, budget_bytes))
                return {}

        arena = Arena()
        gate.install(arena, Owners())
        self.assertEqual(gate.offload_blocks({7: "h7"}), 0)
        # Nothing was copied or unmapped: fail closed on data correctness.
        self.assertEqual(arena.offloads, [])
        self.assertEqual(gate.offload_status(),
                         {"blocks": 0, "pages": 0, "bytes": 0})

    def test_busy_mirror_enqueues_periodically_and_skips_pressure(self):
        from unittest.mock import patch

        value = NS(_gate_pressure=False, _tp_host_backed={1: 2})
        value._bump_offload = Scheduler._bump_offload.__get__(value)
        value._async_host_offload_enabled = lambda: True
        calls = []
        value._async_mirror_warm_prefixes = lambda: calls.append(1) or 5
        with patch.dict(os.environ, {
                'KVCACHED_NATIVE_OFFLOAD_MIRROR_EVERY_STEPS': '4'}):
            for _ in range(8):
                Scheduler._maybe_mirror_on_busy(value, False)
            self.assertEqual(len(calls), 2)
            self.assertEqual(value._offload_stats['mirror_calls'], 2)
            self.assertEqual(value._offload_stats['queued'], 10)
            value._gate_pressure = True
            Scheduler._maybe_mirror_on_busy(value, False)
            self.assertEqual(len(calls), 2)
            value._gate_pressure = False
            Scheduler._maybe_mirror_on_busy(value, True)
            self.assertEqual(len(calls), 2)
        value = NS(_gate_pressure=False, _tp_host_backed={})
        value._async_host_offload_enabled = lambda: False
        value._async_mirror_warm_prefixes = lambda: self.fail('disabled')
        for _ in range(8):
            Scheduler._maybe_mirror_on_busy(value, False)


class ValveRefreshTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.env = patch.dict(os.environ, KVCACHED_NATIVE_ADMIT_VALVE='1',
                              KVCACHED_NATIVE_ADMIT_CAP='16',
                              KVCACHED_NATIVE_ADMIT_VALVE_RATIO='0.85')
        self.env.start()
        gate.clear()
        self.addCleanup(self.env.stop)

    @staticmethod
    def rows(active=(4000, 5000)):
        return [dict(rank=rank, ok=True, mapped_bytes=40_000, free_bytes=10_000,
                     total_bytes=100_000, non_kv_bytes=75_000,
                     active_physical_bytes=value) for rank, value in enumerate(active)]

    def scheduler(self, rows=None):
        calls = []
        def rpc(method, kwargs=None):
            calls.append(kwargs)
            if isinstance(rows, Exception):raise rows
            return self.rows() if rows is None else rows
        value = MultiRankShrinkTests()._scheduler(rpc, free_blocks=99, kv_bytes=20_000)
        value.vllm_config = NS(parallel_config=NS(world_size=2))
        value._gate_total_bytes = 100_000
        value._gate_non_kv_bytes = 75_000
        value._gate_mapped_bytes = 40_000
        value._gate_free_bytes = 10_000
        value._gate_active_physical_bytes = 19_000
        value._gate_telemetry_ts = value._valve_probe_attempt_ts = 0.0
        value._valve_poll_s = 0.25
        value._valve_refreshes = value._valve_refresh_failures = 0
        value._dynamic_seq_logged = value._dynamic_active_limit = 3
        value.max_num_active_reqs = 3
        value.running = ['r1', 'r2', 'r3']
        value.waiting = ['r4', 'r5']
        value._kvcached_epoch = 7  # deliberately away from heartbeat epoch16
        return value, calls

    def test_stale_closed_valve_rechecks_and_reopens_before_epoch_heartbeat(self):
        from unittest.mock import patch
        value, calls = self.scheduler()
        with patch.object(time, 'monotonic', return_value=100.0):
            value._apply_dynamic_seq_limit()
        self.assertEqual(calls, [{'action':'status'}])
        self.assertEqual(value.max_num_active_reqs, 16)
        self.assertEqual(value._gate_active_physical_bytes, 5000)
        self.assertEqual(value._valve_refreshes, 1)
        self.assertEqual(value._kvcached_epoch, 7)
        self.assertEqual(value.max_num_running_reqs, 32)

    def test_open_valve_and_empty_waiting_queue_do_not_add_rpc(self):
        for queued, active in [(True, 5000), (False, 19_000)]:
            value, calls = self.scheduler()
            value.waiting = ['r4'] if queued else []
            value._gate_active_physical_bytes = active
            value._apply_dynamic_seq_limit()
            self.assertEqual(calls, [])

    def test_fresh_sample_and_failed_attempt_are_throttled(self):
        from unittest.mock import patch
        value, calls = self.scheduler()
        value._gate_telemetry_ts = 99.9
        with patch.object(time, 'monotonic', return_value=100.0):
            value._apply_dynamic_seq_limit()
        self.assertEqual(calls, [])
        self.assertEqual(value.max_num_active_reqs, 3)
        with patch.object(time, 'monotonic', return_value=100.16):
            value._apply_dynamic_seq_limit()
        self.assertEqual(len(calls), 1)
        self.assertEqual(value.max_num_active_reqs, 16)

    def test_low_local_hint_never_overrules_workers_retaining_pages(self):
        from unittest.mock import patch
        value, calls = self.scheduler(self.rows((18_000, 19_000)))
        value._page_locality = NS(active_bytes=100)  # excludes worker execution owners
        with patch.object(time, 'monotonic', return_value=100.0):
            value._apply_dynamic_seq_limit()
        self.assertEqual(value.max_num_active_reqs, 3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(value._gate_active_physical_bytes, 19_000)

    def test_incomplete_failed_duplicate_or_invalid_ranks_cannot_reopen(self):
        from unittest.mock import patch
        complete = self.rows()
        bad_samples = [complete[:1], [complete[0], complete[0]],
                       [complete[0], dict(complete[1], ok=False)],
                       [complete[0], dict(complete[1], active_physical_bytes=None)],
                       [complete[0], dict(complete[1], free_bytes=None)],
                       [complete[0], dict(complete[1], total_bytes=True)],
                       [complete[0], dict(complete[1], rank=2)],
                       RuntimeError('rank unreachable')]
        for rows in bad_samples:
            with self.subTest(rows=rows):
                value, calls = self.scheduler(rows)
                with patch.object(time, 'monotonic', return_value=100.0):
                    value._apply_dynamic_seq_limit()
                self.assertEqual(value.max_num_active_reqs, 3)
                self.assertEqual(value._gate_active_physical_bytes, 19_000)
                self.assertEqual(value._valve_refresh_failures, 1)
                with patch.object(time, 'monotonic', return_value=100.1):
                    value._apply_dynamic_seq_limit()
                self.assertEqual(len(calls), 1)

    def test_periodic_status_refresh_is_reused_by_valve(self):
        from unittest.mock import patch
        value, calls = self.scheduler(self.rows((18_000, 19_000)))
        with patch.object(time, 'monotonic', return_value=100.0):value._gate_status()
        with patch.object(time, 'monotonic', return_value=100.1):value._apply_dynamic_seq_limit()
        self.assertEqual(len(calls), 1)
        self.assertEqual(value.max_num_active_reqs, 3)

    def test_refresh_recalculates_budget_from_worst_rank_before_admission(self):
        from unittest.mock import patch
        rows = self.rows((13_000, 14_000))
        rows[1]['non_kv_bytes'] = 80_000
        value, calls = self.scheduler(rows)
        with patch.object(time, 'monotonic', return_value=100.0):value._apply_dynamic_seq_limit()
        self.assertEqual(value._awake_budget_bytes(), 15_000)
        self.assertEqual(value.max_num_active_reqs, 3)  # 14k exceeds new 12.75k threshold
        self.assertEqual(len(calls), 1)


class MultiRankShrinkTests(unittest.TestCase):
    """TP>1 shrink handoff, explicit device key, and RPC-backed valve."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="kvcached-tp-gate-")
        self.saved_env = {k: os.environ.get(k) for k in (
            "KVCACHED_NATIVE_HANDOFF_DIR",
            "KVCACHED_NATIVE_DEVICE_KEY",
            "KVCACHED_NATIVE_ROLE",
            "KVCACHED_NATIVE_ADMIT_VALVE",
            "KVCACHED_NATIVE_ADMIT_VALVE_RATIO",
            "KVCACHED_NATIVE_ADMIT_CAP",
        )}
        os.environ["KVCACHED_NATIVE_HANDOFF_DIR"] = self.tmpdir
        os.environ["KVCACHED_NATIVE_DEVICE_KEY"] = "tp2-shared-pair-0"
        os.environ["KVCACHED_NATIVE_ROLE"] = "llm"

    def tearDown(self):
        gate.clear()
        for key, value in self.saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _scheduler(self, rpc, *, num_blocks=100, free_blocks=100, kv_bytes=10_000):
        value = object.__new__(Scheduler)
        value._native_admission = None
        value._gate_rpc = rpc
        value._gate_pressure = False
        value._gate_total_bytes = 0
        value._gate_non_kv_bytes = 0
        value._gate_mapped_bytes = 0
        value._gate_free_bytes = None
        value._kvcached_epoch = 1
        value._gate_probe_epochs = 16
        value._configured_max_num_seqs = 32
        value._dynamic_seqs = False
        value._wake_reserve_bytes = 4_000
        value._seq_kv_bytes = 1_000
        value._budget_margin_bytes = 1_000
        value._dynamic_seq_logged = None
        value._dynamic_active_limit = None
        value.max_num_running_reqs = 32
        value.max_num_active_reqs = 32
        value.running = []
        pool = NS(num_gpu_blocks=num_blocks,
                  get_num_free_blocks=lambda: free_blocks)
        value.kv_cache_manager = NS(coordinator=NS(block_pool=pool))
        value.cache_config = NS(kv_cache_memory_bytes=kv_bytes)
        value._release_cold_prefix = lambda limit=None: None
        return value

    def test_explicit_device_key_aligns_paths_without_arena(self):
        gate.clear()
        expected = gate.shrink_path()
        wake = gate.wake_path()
        os.environ["KVCACHED_NATIVE_DEVICE_KEY"] = "tp2-shared-pair-0"
        self.assertEqual(gate.shrink_path(), expected)
        self.assertEqual(gate.wake_path(), wake)
        os.environ["KVCACHED_NATIVE_DEVICE_KEY"] = "tp2-shared-pair-1"
        self.assertNotEqual(gate.shrink_path(), expected)

    def test_tp_shrink_fans_out_and_acks_worst_case_ranks(self):
        calls = []

        def rpc(method, kwargs=None):
            action = (kwargs or {}).get("action")
            block_ids = (kwargs or {}).get("block_ids")
            calls.append((action, block_ids))
            if action == "status":
                return [
                    dict(rank=0, ok=True, mapped_bytes=20_000, free_bytes=12_000,
                         total_bytes=100_000, non_kv_bytes=40_000),
                    dict(rank=1, ok=True, mapped_bytes=22_000, free_bytes=10_000,
                         total_bytes=100_000, non_kv_bytes=40_000),
                ]
            if action == "reclaim_excluding" and not block_ids:
                return [
                    dict(rank=0, ok=True, reclaimed=2_000,
                         mapped_bytes=18_000, free_bytes=14_000),
                    dict(rank=1, ok=True, reclaimed=2_000,
                         mapped_bytes=20_000, free_bytes=12_000),
                ]
            if action == "reclaim_excluding" and block_ids:
                return [
                    dict(rank=0, ok=True, reclaimed=10_000,
                         mapped_bytes=8_000, free_bytes=24_000),
                    dict(rank=1, ok=True, reclaimed=10_000,
                         mapped_bytes=10_000, free_bytes=22_000),
                ]
            raise AssertionError(f"unexpected rpc: {action} {block_ids}")

        value = self._scheduler(rpc)
        evicted_batches = []
        value._evict_cold_prefixes = lambda limit=None: (
            evicted_batches.append(limit) or [10, 11])
        gate.request_shrink("llm", 12_000, generation=42)
        value.schedule(NS(total_num_scheduled_tokens=5))

        self.assertEqual(len(evicted_batches), 1)
        self.assertLess(evicted_batches[0], 100)
        self.assertEqual(calls, [
            ("status", None),
            ("reclaim_excluding", []),
            ("reclaim_excluding", [10, 11]),
        ])
        with open(gate.shrink_path() + ".ack", encoding="utf-8") as handle:
            ack = json.load(handle)
        self.assertEqual(ack["generation"], 42)
        self.assertEqual(ack["mapped_bytes"], 10_000)
        self.assertEqual(ack["free_bytes"], 22_000)
        # Already answered generation must not re-fire on the next step.
        calls.clear()
        value.schedule(NS(total_num_scheduled_tokens=5))
        self.assertEqual(calls, [])

    def test_tp_shrink_retries_underestimated_batch_before_ack(self):
        rounds = []

        def rpc(method, kwargs=None):
            ids = (kwargs or {}).get('block_ids') or []
            released = 0 if not ids else (2_000 if len(ids) == 20 else 5_000)
            return [dict(rank=rank, ok=True, mapped_bytes=20_000 - released,
                         free_bytes=10_000 + released,
                         reclaimed=0 if not ids else (2_000 if len(ids) == 20 else 3_000))
                    for rank in range(2)]

        def evict(limit):
            rounds.append(limit)
            return list(range(20)) if len(rounds) == 1 else list(range(20, 50))

        value = self._scheduler(rpc)
        value._evict_cold_prefixes = evict
        value._apply_shrink_rpc(dict(generation=8, bytes=12_000, free_bytes=15_000))
        with open(gate.shrink_path() + '.ack', encoding='utf-8') as handle:
            ack = json.load(handle)
        self.assertEqual(ack['free_bytes'], 15_000)
        self.assertEqual(len(rounds), 2)
        self.assertGreaterEqual(rounds[1], 30)

    def test_tp_shrink_bounds_rounds_when_no_pages_can_be_released(self):
        rounds = []

        def rpc(method, kwargs=None):
            return [dict(rank=rank, ok=True, mapped_bytes=20_000,
                         free_bytes=10_000, reclaimed=0) for rank in range(2)]

        value = self._scheduler(rpc)
        value._evict_cold_prefixes = lambda limit: rounds.append(limit) or [len(rounds)]
        value._apply_shrink_rpc(dict(generation=9, bytes=12_000, free_bytes=15_000))
        with open(gate.shrink_path() + '.ack', encoding='utf-8') as handle:
            ack = json.load(handle)
        self.assertEqual(len(rounds), 8)
        self.assertEqual(ack['free_bytes'], 10_000)

    def test_tp_shrink_skips_eviction_when_free_target_already_met(self):
        calls = []

        def rpc(method, kwargs=None):
            action = (kwargs or {}).get("action")
            calls.append(action)
            return [
                dict(rank=0, ok=True, mapped_bytes=20_000, free_bytes=52_000,
                     total_bytes=100_000, non_kv_bytes=40_000),
                dict(rank=1, ok=True, mapped_bytes=21_000, free_bytes=50_000,
                     total_bytes=100_000, non_kv_bytes=40_000),
            ]

        value = self._scheduler(rpc)
        evicted = []
        value._evict_cold_prefixes = lambda limit=None: evicted.append(limit) or []
        gate._write_json(gate.shrink_path(), dict(
            ts=time.time(), target="llm", bytes=12_000,
            free_bytes=45_000, generation=7))
        value.schedule(NS(total_num_scheduled_tokens=1))

        self.assertEqual(calls, ["status"])
        self.assertEqual(evicted, [])
        with open(gate.shrink_path() + ".ack", encoding="utf-8") as handle:
            ack = json.load(handle)
        self.assertEqual(ack["generation"], 7)
        self.assertEqual(ack["mapped_bytes"], 21_000)
        self.assertEqual(ack["free_bytes"], 50_000)

    def test_tp_dynamic_admission_and_valve_use_rpc_telemetry(self):
        os.environ["KVCACHED_NATIVE_ADMIT_VALVE"] = "1"
        os.environ["KVCACHED_NATIVE_ADMIT_VALVE_RATIO"] = "0.85"
        os.environ["KVCACHED_NATIVE_ADMIT_CAP"] = "16"

        def rpc(method, kwargs=None):
            return [
                dict(rank=0, ok=True, mapped_bytes=5_000, free_bytes=50_000,
                     total_bytes=100_000, non_kv_bytes=75_000),
                dict(rank=1, ok=True, mapped_bytes=6_000, free_bytes=48_000,
                     total_bytes=100_000, non_kv_bytes=75_000),
            ]

        # ceiling = 100_000 - 75_000 - 4_000 - 1_000 = 20_000
        # 50% active (10_000 < 0.85 * 20_000 = 17_000) -> opens to CAP=16
        value = self._scheduler(rpc, num_blocks=100, free_blocks=50, kv_bytes=20_000)
        value._apply_dynamic_seq_limit()
        self.assertEqual(value._awake_budget_bytes(), 20_000)
        self.assertEqual(value.max_num_active_reqs, 16)

        # 90% active (18_000 >= 17_000) with 3 running -> throttles to 3
        value.running = ["r1", "r2", "r3"]
        value.kv_cache_manager.coordinator.block_pool.get_num_free_blocks = lambda: 10
        value._apply_dynamic_seq_limit()
        self.assertEqual(value.max_num_active_reqs, 3)

    def test_tp_valve_uses_worst_rank_physical_amplification(self):
        from unittest.mock import patch

        def rpc(method, kwargs=None):
            return [dict(rank=rank, ok=True, mapped_bytes=40_000,
                         free_bytes=10_000, total_bytes=100_000,
                         non_kv_bytes=75_000,
                         active_physical_bytes=18_000 + rank * 1000)
                    for rank in range(2)]

        value = self._scheduler(rpc, free_blocks=99, kv_bytes=20_000)
        value.running = ['r1', 'r2', 'r3']
        with patch.dict(os.environ, KVCACHED_NATIVE_ADMIT_VALVE='1',
                        KVCACHED_NATIVE_ADMIT_CAP='16'):
            value._apply_dynamic_seq_limit()
        self.assertEqual(value._active_kv_bytes(), 19_000)
        self.assertEqual(value.max_num_active_reqs, 3)

    def test_physical_preempt_refreshes_stale_owner_sample(self):
        from unittest.mock import patch

        def rpc(method, kwargs=None):
            return [dict(rank=rank, ok=True, mapped_bytes=40_000,
                         free_bytes=10_000, total_bytes=100_000,
                         non_kv_bytes=75_000, active_physical_bytes=3000)
                    for rank in range(2)]

        value = self._scheduler(rpc, free_blocks=99, kv_bytes=20_000)
        value._gate_active_physical_bytes = 25_000
        value._gate_total_bytes = 100_000
        value._gate_non_kv_bytes = 75_000
        value.running = [NS(request_id='r1')]
        value._preempt_request = lambda *a, **k: self.fail('stale preemption')
        with patch.dict(os.environ, KVCACHED_NATIVE_PREEMPT_OVERWATER='1'):
            value._preempt_over_water()
        self.assertEqual(len(value.running), 1)
        self.assertEqual(value._active_kv_bytes(), 3000)

    def test_shared_page_overwater_preempts_even_with_low_logical_use(self):
        from unittest.mock import patch

        def rpc(method, kwargs=None):
            return [dict(rank=rank, ok=True, mapped_bytes=40_000,
                         free_bytes=10_000, total_bytes=100_000,
                         non_kv_bytes=75_000, active_physical_bytes=25_000)
                    for rank in range(2)]

        value = self._scheduler(rpc, free_blocks=99, kv_bytes=20_000)
        value._gate_rows('status')
        victim = NS(request_id='r2')
        value.running = [NS(request_id='r1'), victim]
        value._request_blocks_can_be_freed = lambda request: True
        queued = []
        value._preempt_request = lambda request, *a, **k: queued.append(request)
        with patch.dict(os.environ, KVCACHED_NATIVE_PREEMPT_OVERWATER='1'):
            value._preempt_over_water()
        self.assertEqual(queued, [victim])
        self.assertEqual(len(value.running), 1)

    def test_burst_cap_does_not_lower_overwater_line(self):
        """Physical amplification above the soft cap must not preempt."""
        from unittest.mock import patch

        value = self._scheduler(lambda *a, **k: [], free_blocks=99,
                                kv_bytes=20_000)
        value._gate_rpc = None
        value._uncapped_active_budget_bytes = lambda: 48 << 30
        value._active_budget_bytes = lambda: 30 << 30
        value._active_kv_bytes = lambda: 34 << 30
        value.running = [NS(request_id='r1'), NS(request_id='r2')]
        value._request_blocks_can_be_freed = lambda request: True
        queued = []
        value._preempt_request = lambda request, *a, **k: queued.append(request)
        with patch.dict(os.environ, KVCACHED_NATIVE_PREEMPT_OVERWATER='1'):
            value._preempt_over_water()
        self.assertEqual(queued, [])

        value._active_kv_bytes = lambda: 46 << 30  # above 48 * 0.95
        with patch.dict(os.environ, KVCACHED_NATIVE_PREEMPT_OVERWATER='1'):
            value._preempt_over_water()
        self.assertEqual(len(queued), 1)

    def test_shrink_blocks_uses_free_deficit_target_not_million_blocks(self):
        gib = 1 << 30
        value = self._scheduler(None, num_blocks=1000, free_blocks=500,
                                kv_bytes=20 * gib)
        shrink = {'bytes': 20 * gib, 'free_bytes': 24 * gib}
        original_mapped = gate.mapped_bytes
        original_free = gate.device_free_bytes
        try:
            gate.mapped_bytes = lambda: 20 * gib
            gate.device_free_bytes = lambda: 23 * gib
            target = value._shrink_mapped_target(shrink)
            self.assertEqual(target, 19 * gib)
            limit = value._shrink_blocks(shrink)
            self.assertGreater(limit, 0)
            self.assertLess(limit, 100)
            self.assertNotEqual(limit, 1 << 20)
            # When already below target (23 >= 24 false -> say 25 free -> target=mapped),
            # no blocks should be evicted.
            gate.device_free_bytes = lambda: 25 * gib
            self.assertEqual(value._shrink_blocks(shrink), 0)
        finally:
            gate.mapped_bytes = original_mapped
            gate.device_free_bytes = original_free

    def test_tp_shrink_caps_single_round_overshoot_from_low_observed_yield(self):
        gib = 1 << 30
        mib = 1 << 20
        rounds = []
        mapped = [31 * gib]
        free = [23 * gib]

        def rpc(method, kwargs=None):
            action = (kwargs or {}).get("action")
            ids = (kwargs or {}).get("block_ids") or []
            if action == "reclaim_excluding" and ids:
                if len(rounds) == 1:
                    # Low initial yield (shared pages): 2 MiB across ~188 blocks.
                    reclaimed = 2 * mib
                else:
                    reclaimed = 2 * gib
                mapped[0] -= reclaimed
                free[0] += reclaimed
                return [dict(rank=rank, ok=True, mapped_bytes=mapped[0],
                             free_bytes=free[0], reclaimed=reclaimed)
                        for rank in range(2)]
            return [dict(rank=rank, ok=True, mapped_bytes=mapped[0],
                         free_bytes=free[0], reclaimed=0)
                    for rank in range(2)]

        value = self._scheduler(rpc, num_blocks=2912, free_blocks=1000,
                                kv_bytes=32 * gib)
        next_block = [0]

        def evict(limit):
            rounds.append(limit)
            start = next_block[0]
            next_block[0] += limit
            return list(range(start, start + limit))

        value._evict_cold_prefixes = evict
        value._apply_shrink_rpc(
            dict(generation=11, bytes=24 * gib, free_bytes=25 * gib))
        self.assertEqual(len(rounds), 2)
        # Base estimate is ~188 blocks for 2 GiB deficit; round 2 must stay
        # capped at <= 2 * base_limit instead of exploding to ~1,700+ blocks.
        self.assertLessEqual(rounds[1], 2 * rounds[0])
        self.assertGreaterEqual(free[0], 25 * gib)


class RestoreFailureHandlingTests(unittest.TestCase):
    """4 MiB backup / 2 MiB quota: restore failures propagate and fail closed."""

    MIB = 1 << 20

    def setUp(self):
        gate._offload_pages.clear()
        gate._offload_blocks.clear()
        gate._offload_bytes = 0
        gate._restore_failures.clear()
        gate.clear()

    def tearDown(self):
        self.setUp()

    def _make_quota_arena(self, quota_bytes=2 * MIB, page_bytes=2 * MIB):
        class QuotaResidency:
            def __init__(self):
                self.storages = {"0": NS(page_bytes=page_bytes)}
                self.mapped = {"0": set()}

        class FakeSlice:
            def copy_(self, _src):
                return None

        class FakeTensor:
            def __getitem__(self, _span):
                return FakeSlice()

        class QuotaArena:
            def __init__(self, limit):
                self.limit = limit
                self.residency = QuotaResidency()
                self.raw = {"0": FakeTensor()}
                self.operations = NS(
                    physical_budget_state=lambda: dict(
                        budget_bytes=self.limit,
                        charged_bytes=sum(
                            len(pages) * self.residency.storages[k].page_bytes
                            for k, pages in self.residency.mapped.items()
                        ),
                    )
                )

            def ensure(self, wanted):
                extra = sum(
                    len(set(offsets) - self.residency.mapped.get(k, set()))
                    * self.residency.storages[k].page_bytes
                    for k, offsets in wanted.items()
                )
                charged = self.operations.physical_budget_state()["charged_bytes"]
                if charged + extra > self.limit:
                    raise RuntimeError("capacity_exhausted: quota exceeded")
                for k, offsets in wanted.items():
                    self.residency.mapped[k].update(offsets)
                return extra

        class Layout:
            groups = [0]

            @staticmethod
            def pages_for(pairs):
                pages = set()
                for _group, block_id in pairs:
                    if block_id == 7:
                        pages.update({0, 2 * RestoreFailureHandlingTests.MIB})
                    else:
                        pages.add(block_id * page_bytes)
                return {"0": pages}

        owners = NS(layout=Layout())
        arena = QuotaArena(quota_bytes)
        gate.install(arena, owners)
        return arena

    def test_restore_failure_reports_result_and_keeps_host_copy(self):
        self._make_quota_arena(quota_bytes=2 * self.MIB)
        gate._offload_blocks[7] = {
            "hash": "h7",
            "pages": [("0", 0), ("0", 2 * self.MIB)],
        }
        gate._offload_pages[("0", 0)] = (b"a" * (2 * self.MIB), 0, 2 * self.MIB)
        gate._offload_pages[("0", 2 * self.MIB)] = (
            b"b" * (2 * self.MIB), 0, 2 * self.MIB
        )
        gate._offload_bytes = 4 * self.MIB

        result = gate.restore_offloaded_result({7: "h7"})
        self.assertEqual(result["restored_bytes"], 0)
        self.assertIn(7, result["failed_blocks"])
        self.assertIn(7, gate.offloaded_block_ids())
        self.assertEqual(gate.offload_status()["bytes"], 4 * self.MIB)
        stats = gate.restore_stats()
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["failed_bytes"], 4 * self.MIB)

    def test_admit_restore_refuses_hit_under_4mib_backup_2mib_quota(self):
        arena = self._make_quota_arena(quota_bytes=2 * self.MIB)
        gate._offload_blocks[7] = {
            "hash": "h7",
            "pages": [("0", 0), ("0", 2 * self.MIB)],
        }
        gate._offload_pages[("0", 0)] = (b"a" * (2 * self.MIB), 0, 2 * self.MIB)
        gate._offload_pages[("0", 2 * self.MIB)] = (
            b"b" * (2 * self.MIB), 0, 2 * self.MIB
        )
        gate._offload_bytes = 4 * self.MIB

        sched = object.__new__(Scheduler)
        sched._restore_reserve = 0
        sched._restore_credit = None
        sched._restore_skipped = 0
        sched._restore_skipped_bytes = 0
        sched._restore_rejected_total = 0
        sched._restore_rejected_bytes_total = 0
        sched._restore_deferred_total = 0
        sched._step_restore_rejected = False
        sched._restore_failed = 0
        sched._restore_deferred = 0

        block = NS(block_id=7, block_hash="h7")
        # 1) Rejected upfront by available_budget_bytes() (2 MiB < 4 MiB).
        self.assertIsNone(sched._admit_restore([block]))
        self.assertTrue(sched._step_restore_rejected)
        self.assertEqual(sched._restore_skipped, 1)
        self.assertIn(7, gate.offloaded_block_ids())

        # 2) Even if _restore_room() optimistically grants room, actual
        # restore_offloaded_result() failure still rejects the cache hit.
        sched._restore_credit = 8 * self.MIB
        sched._step_restore_rejected = False
        arena.limit = 2 * self.MIB
        self.assertIsNone(sched._admit_restore([block]))
        self.assertTrue(sched._step_restore_rejected)
        self.assertEqual(sched._restore_failed, 1)
        self.assertIn(7, gate.offloaded_block_ids())

    def test_recompute_deferral_lets_smaller_ready_request_proceed(self):
        self._make_quota_arena(quota_bytes=2 * self.MIB)
        sched = object.__new__(Scheduler)
        sched._restore_gate = True
        sched._step_restore_rejected = True
        sched._restore_deferred = 0
        sched._restore_deferred_total = 0
        sched.cache_config = NS(block_size=16, kv_cache_memory_bytes=16 * self.MIB)
        pool = NS(num_gpu_blocks=8, get_cached_block=lambda *a, **k: None)
        freed = []
        sched.kv_cache_manager = NS(
            coordinator=NS(block_pool=pool),
            free=lambda req: freed.append(req.request_id),
        )

        # Parent scheduler without _ec_transfer_pending falls back cleanly.
        req_large = NS(request_id="req-a", num_tokens=32, num_computed_tokens=0)
        req_small = NS(request_id="req-b", num_tokens=16, num_computed_tokens=0)
        self.assertTrue(sched._ec_transfer_pending(req_large, 0))
        self.assertFalse(sched._ec_transfer_pending(req_small, 0))
        self.assertEqual(sched._restore_deferred, 1)
        self.assertEqual(sched._restore_deferred_total, 1)

        # Guarded allocate_slots rolls back if an unbackable block (id=7, 4 MiB)
        # slips through, while allowing a 2 MiB block (id=1).
        def guarded_allocate(request, block_ids):
            new_blocks = NS(get_block_ids=lambda: [block_ids])
            if (sched._step_restore_rejected and gate.installed()):
                extracted = sched._extract_block_ids(new_blocks)
                if extracted and not gate.ensure_blocks(extracted):
                    if getattr(request, "num_computed_tokens", 0) == 0:
                        sched.kv_cache_manager.free(request)
                    sched._restore_deferred += 1
                    sched._restore_deferred_total += 1
                    return None
            return new_blocks

        self.assertIsNone(guarded_allocate(req_large, [7]))
        self.assertEqual(freed, ["req-a"])
        ok_blocks = guarded_allocate(req_small, [1])
        self.assertIsNotNone(ok_blocks)

    def test_worker_fails_closed_on_restore_failure(self):
        worker_src = (
            ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        ).read_text(encoding="utf-8")
        self.assertIn("restore_offloaded_result(hashes)", worker_src)
        self.assertIn("kvcached_restore_failed", worker_src)


class StoragePagePolicyTests(unittest.TestCase):
    """A1 page-size planner aligns misaligned sub-granularity strides."""

    MIB = 1 << 20

    @classmethod
    def setUpClass(cls):
        import math

        storage_src = ROOT / "kvcached/integration/vllm/native_storage.py"
        tree = ast.parse(storage_src.read_text(encoding="utf-8"))
        wanted = {"_lcm", "_plan_one_page", "plan_storage_page_sizes"}
        nodes = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in wanted
        ]
        ns = {"math": math}
        exec(compile(ast.Module(body=nodes, type_ignores=[]),
                     str(storage_src), "exec"), ns)
        cls.plan = staticmethod(ns["plan_storage_page_sizes"])
        cls.plan_one = staticmethod(ns["_plan_one_page"])

    def test_qwen36_tp2_misaligned_sub_granularity_promotes_to_18mib(self):
        # Qwen3.6 TP=2 observed layout: 4 storages, block_bytes=1,179,648 (1.125 MiB).
        cfg = NS(
            num_blocks=2912,
            kv_cache_tensors=[
                NS(size=34351349760, block_stride=1179648,
                   layers=[f"l{i}" for i in range(10)])
                for _ in range(4)
            ],
            kv_cache_groups=[
                NS(layer_names=[f"l{i}" for i in range(10)])
                for _ in range(1)
            ],
        )
        res = self.plan(cfg, 2 * self.MIB)
        self.assertEqual(res["pages"], [18 * self.MIB] * 4)

    def test_exact_sub_granularity_divisors_keep_2mib_pages(self):
        for stride in (65536, 262144, 1048576):
            self.assertEqual(
                self.plan_one(1 << 30, stride, 2 * self.MIB, 10,
                              192 * self.MIB, 32 * self.MIB),
                2 * self.MIB,
            )

    def test_excessive_lcm_unit_or_pack_count_falls_back_to_granularity(self):
        # Odd stride -> lcm exceeds cap_bytes / 32 blocks per page -> falls back to 2 MiB.
        self.assertEqual(
            self.plan_one(1 << 30, (2 * self.MIB) - 4096, 2 * self.MIB, 10,
                          192 * self.MIB, 32 * self.MIB),
            2 * self.MIB,
        )

    def test_qwen38_attention_above_granularity_stays_14mib(self):
        # 3.5 MiB block_stride -> lcm(3.5 MiB, 2 MiB) = 14 MiB.
        self.assertEqual(
            self.plan_one(20 << 30, 3670016, 2 * self.MIB, 64,
                          192 * self.MIB, 32 * self.MIB),
            14 * self.MIB,
        )


class _LinkedQueue:
    """Minimal doubly-linked free queue matching vLLM's FreeKVCacheBlockQueue."""

    def __init__(self, blocks):
        self.fake_free_list_head = NS(prev_free_block=None, next_free_block=None)
        self.fake_free_list_tail = NS(prev_free_block=None, next_free_block=None)
        self.fake_free_list_head.next_free_block = self.fake_free_list_tail
        self.fake_free_list_tail.prev_free_block = self.fake_free_list_head
        self.num_free_blocks = 0
        for blk in blocks:
            self.append(blk)

    def append(self, blk):
        prev = self.fake_free_list_tail.prev_free_block
        prev.next_free_block = blk
        blk.prev_free_block = prev
        blk.next_free_block = self.fake_free_list_tail
        self.fake_free_list_tail.prev_free_block = blk
        self.num_free_blocks += 1

    def append_n(self, blocks):
        for blk in blocks:
            self.append(blk)

    def prepend_n(self, blocks):
        for blk in reversed(blocks):
            first = self.fake_free_list_head.next_free_block
            self.fake_free_list_head.next_free_block = blk
            blk.prev_free_block = self.fake_free_list_head
            blk.next_free_block = first
            first.prev_free_block = blk
            self.num_free_blocks += 1

    def remove(self, blk):
        blk.prev_free_block.next_free_block = blk.next_free_block
        blk.next_free_block.prev_free_block = blk.prev_free_block
        blk.prev_free_block = None
        blk.next_free_block = None
        self.num_free_blocks -= 1

    def popleft(self):
        blk = self.fake_free_list_head.next_free_block
        self.remove(blk)
        return blk

    def popleft_n(self, n):
        out = []
        for _ in range(n):
            blk = self.fake_free_list_head.next_free_block
            self.remove(blk)
            out.append(blk)
        return out

    def ids(self):
        out = []
        node = self.fake_free_list_head.next_free_block
        while node is not self.fake_free_list_tail:
            out.append(node.block_id)
            node = node.next_free_block
        return out


class ActiveZoneAllocationTests(unittest.TestCase):
    """Active-zone partitioning, cold-zone page eviction, and fast path."""

    @staticmethod
    def _block(bid, *, cached=True):
        return NS(
            block_id=bid,
            is_null=False,
            ref_cnt=0,
            block_hash=f"h{bid}" if cached else None,
            prev_free_block=None,
            next_free_block=None,
        )

    def test_active_zone_allocator_prefers_low_zone_then_spills_preserving_lru(self):
        # Cached high-zone blocks sit ahead of cached low-zone ones; both
        # uncached buckets come strictly before any cached block.
        blocks = [
            self._block(10, cached=True),
            self._block(11, cached=True),
            self._block(2, cached=True),
            self._block(12, cached=False),
            self._block(5, cached=True),
            self._block(1, cached=False),
        ]
        queue = _LinkedQueue(blocks)
        pool = NS(free_block_queue=queue)
        sched = object.__new__(Scheduler)
        sched._install_active_zone_allocator(pool, cutoff=8, page_blocks=4)

        # Priority order: low_uncached [1] -> high_uncached [12]
        # -> low_cached [2, 5] -> high_cached [10]. Must NOT overwrite low_cached
        # before consuming uncached block 12 in high zone!
        got = queue.popleft_n(5)
        self.assertEqual([b.block_id for b in got], [1, 12, 2, 5, 10])
        self.assertEqual(queue.num_free_blocks, 1)
        self.assertEqual(queue.ids(), [11])

    def test_active_zone_o1_index_tracks_queue_mutations_and_evictions(self):
        b1 = self._block(1, cached=True)
        b2 = self._block(2, cached=True)
        b10 = self._block(10, cached=False)
        b11 = self._block(11, cached=True)
        queue = _LinkedQueue([b11, b2])
        evicted_ids = []
        pool = NS(
            free_block_queue=queue,
            evict_blocks=lambda ids: evicted_ids.append(set(ids)),
        )
        sched = object.__new__(Scheduler)
        sched._install_active_zone_allocator(pool, cutoff=8, page_blocks=4)

        # Prepend b1 (low_cached) and append b10 (high_uncached).
        queue.prepend_n([b1])
        queue.append(b10)
        # Evict b2 so it moves from low_cached to low_uncached cleanly.
        b2.block_hash = None
        pool.evict_blocks({2})
        self.assertEqual(evicted_ids, [{2}])
        # Remove b10 manually via remove().
        queue.remove(b10)
        # Remaining free order: low_uncached [2], then low_cached [1], then high_cached [11].
        got = queue.popleft_n(3)
        self.assertEqual([b.block_id for b in got], [2, 1, 11])
        self.assertEqual(queue.num_free_blocks, 0)

    def test_active_zone_sees_aliases_added_after_install(self):
        # Empty dict at install time must stay aliased, not be replaced by {}.
        aliases = {}
        b_low = self._block(2, cached=False)
        b_high = self._block(10, cached=False)
        queue = _LinkedQueue([b_low, b_high])
        pool = NS(free_block_queue=queue, cached_block_hashes_by_block=aliases)
        sched = object.__new__(Scheduler)
        sched._install_active_zone_allocator(pool, cutoff=8, page_blocks=4)

        # Simulate freeing a low block whose hash was registered only in aliases.
        queue.remove(b_low)
        aliases[2] = {"partial-hash-2"}
        queue.append(b_low)

        got = queue.popleft_n(1)
        self.assertEqual([b.block_id for b in got], [10])

    def test_cold_eviction_groups_high_zone_complete_pages_first(self):
        # cutoff=8, page_blocks=4:
        # Page 2 (8..11) has 2 cold blocks; Page 3 (12..15) has 4 (complete page);
        # Low zone (0..7) has [1, 2, 3] oldest in queue.
        blocks = [self._block(bid) for bid in (1, 2, 3, 8, 9, 12, 13, 14, 15)]
        queue = _LinkedQueue(blocks)
        pool = NS(
            free_block_queue=queue,
            cached_block_hashes_by_block={},
            _reuse_watchers=set(),
        )
        sched = object.__new__(Scheduler)
        sched._prefix_value = None
        sched._active_zone_cutoff = 8
        sched._active_zone_page_blocks = 4
        sched.kv_cache_manager = NS(coordinator=NS(block_pool=pool))

        # Evicting 4 blocks must pick the complete high-zone page [12, 13, 14, 15].
        selected = sched._select_cold_nodes(limit=4, warm=False)
        self.assertEqual(sorted(b.block_id for b in selected), [12, 13, 14, 15])

        # Evicting 7 spills to page [8, 9] then low-zone oldest block 1.
        selected_more = sched._select_cold_nodes(limit=7, warm=False)
        self.assertEqual(sorted(b.block_id for b in selected_more),
                         [1, 8, 9, 12, 13, 14, 15])

    def test_worker_zero_growth_fast_path_skips_ensure_and_mem_get_info(self):
        worker_src = ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        tree = ast.parse(worker_src.read_text(encoding="utf-8"))
        worker_cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "NativeElasticWorker"
        )
        method = next(
            node for node in worker_cls.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_elastic_residency"
        )
        ns = {
            "native_gate": gate,
            "os": os,
            "time": time,
            "is_capacity_rejection": lambda _err: False,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]),
                     str(worker_src), "exec"), ns)
        elastic_fn = ns["_elastic_residency"]

        ensure_calls = []

        class Residency:
            mapped = {"0": {0, 4}}
            uninitialized = {"0": set()}
            storages = {"0": NS(page_bytes=4)}
            poisoned = False

        class Arena:
            residency = Residency()

            def ensure(self, req):
                ensure_calls.append(req)
                if self.residency.poisoned:
                    raise RuntimeError("Residency poisoned")
                return 0

        gate.install(Arena(), NS(layout=NS(groups=[0]),
                               required_pages=lambda: {"0": {0}}))
        try:
            fake_self = NS(native_arena=Arena())
            required = {"0": {0}}
            snapshot = NS(hashes={})
            res = elastic_fn(fake_self, required, snapshot)
            self.assertEqual(res, 0)
            self.assertEqual(ensure_calls, [])

            # A poisoned residency must NEVER take the zero-growth fast path.
            fake_self.native_arena.residency.poisoned = True
            with self.assertRaises(RuntimeError):
                elastic_fn(fake_self, required, snapshot)
            self.assertEqual(len(ensure_calls), 1)
        finally:
            gate.clear()


class ReuseMappedUnderPressureTests(unittest.TestCase):
    def _scheduler(self, *, reuse_mapped=True, locality=None):
        value = object.__new__(Scheduler)
        value._native_admission = None
        value._gate_rpc = None
        value._gate_pressure = False
        value._gate_peer_release = False
        value._gate_total_bytes = 0
        value._gate_non_kv_bytes = 0
        value._gate_mapped_bytes = 0
        value._gate_active_physical_bytes = None
        value._gate_free_bytes = None
        value._gate_headroom_bytes = None
        value._gate_probe_epochs = 16
        value._kvcached_epoch = 16
        value._last_step_was_idle = True
        value._gate_last_probe_ts = 0.0
        value._gate_new_req_probe_s = 0.5
        value._reuse_mapped_enabled = reuse_mapped
        value._reuse_mapped_switch_ts = 0.0
        value._reuse_mapped_min_dwell_s = 2.0
        value._page_locality = locality
        value._dynamic_seqs = False
        value._restore_gate = False
        value._ownership_encoder = None
        value.kv_cache_manager = NS(
            coordinator=NS(
                single_type_managers=(),
                block_pool=NS(blocks=[]),
            )
        )
        return value

    def test_reuse_mapped_hysteresis_and_offload_guard(self):
        from unittest.mock import patch

        class FakeLocality:
            def __init__(self):
                self.reuse_mapped = False
                self.switches = []

            def set_reuse_mapped(self, enabled):
                enabled = bool(enabled)
                if enabled == self.reuse_mapped:
                    return False
                self.reuse_mapped = enabled
                self.switches.append(enabled)
                return True

        locality = FakeLocality()
        value = self._scheduler(reuse_mapped=True, locality=locality)
        value._reuse_mapped_min_dwell_s = 0.0
        budget = 20 << 30
        with patch.dict(os.environ, {"KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(2 << 30)}):
            # Partial rows (missing charged_bytes) keep _gate_headroom_bytes as None -> no switch.
            value._update_gate_telemetry([dict(rank=0, budget_bytes=budget)])
            self.assertIsNone(value._gate_headroom_bytes)
            self.assertFalse(locality.reuse_mapped)

            # Headroom 4 GiB (> enter 3 GiB): stay off.
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (5 << 30)),
                dict(rank=1, budget_bytes=budget, charged_bytes=budget - (4 << 30)),
            ])
            self.assertEqual(value._gate_headroom_bytes, 4 << 30)
            self.assertFalse(locality.reuse_mapped)

            # Worst rank headroom 3 GiB (<= enter 3 GiB): enter reuse_mapped.
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (6 << 30)),
                dict(rank=1, budget_bytes=budget, charged_bytes=budget - (3 << 30)),
            ])
            self.assertTrue(locality.reuse_mapped)

            # Headroom rises to 4 GiB (< exit 5 GiB): stay on (hysteresis).
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (4 << 30)),
                dict(rank=1, budget_bytes=budget, charged_bytes=budget - (4 << 30)),
            ])
            self.assertTrue(locality.reuse_mapped)

            # Headroom rises to 5 GiB (>= exit 5 GiB): exit reuse_mapped.
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (5 << 30)),
                dict(rank=1, budget_bytes=budget, charged_bytes=budget - (6 << 30)),
            ])
            self.assertFalse(locality.reuse_mapped)
            self.assertEqual(locality.switches, [True, False])

            # Enter again, then ensure offloaded prefixes disable reuse_mapped immediately.
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (2 << 30)),
            ])
            self.assertTrue(locality.reuse_mapped)
            with patch.object(gate, "offloaded_block_ids", return_value={7}):
                value._sync_reuse_mapped_mode()
            self.assertFalse(locality.reuse_mapped)

    def test_busy_step_tolerates_none_new_block_ids(self):
        # The first engine step can report new_block_ids_to_zero=None; the
        # emergency-headroom check must treat it as an empty list.
        value = self._scheduler(reuse_mapped=False)
        value._gate_rpc = lambda method, kwargs=None: [
            dict(rank=0, ok=True, pressure=False, peer_release_pending=False,
                 reclaimed=0, budget_bytes=20 << 30,
                 charged_bytes=(20 << 30) - (1 << 20))]
        value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                          new_block_ids_to_zero=None,
                          kv_cache_block_copies=()))

    def test_headroom_gated_pressure_maintenance(self):
        from unittest.mock import patch

        actions = []

        def run_step(reuse_mapped, headroom_bytes, pressure=True):
            actions.clear()
            value = self._scheduler(reuse_mapped=reuse_mapped)

            def rpc(method, kwargs=None):
                actions.append(kwargs["action"])
                row = dict(rank=0, ok=True, pressure=pressure,
                           peer_release_pending=False, reclaimed=0,
                           budget_bytes=20 << 30)
                if headroom_bytes is not None:
                    row["charged_bytes"] = (20 << 30) - headroom_bytes
                return [row]

            value._gate_rpc = rpc
            value._evict_cold_prefixes = lambda limit: []
            value.schedule(NS(total_num_scheduled_tokens=4,
                              scheduled_new_reqs=(),
                              new_block_ids_to_zero=(),
                              kv_cache_block_copies=()))
            return list(actions)

        with patch.dict(os.environ, {"KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(2 << 30)}):
            # Flag enabled, headroom >= reserve (2 GiB): skip maintenance RPC.
            self.assertEqual(run_step(True, 2 << 30), ["status"])
            # Flag enabled, headroom < reserve (2 GiB - 1): run maintenance RPC.
            self.assertEqual(run_step(True, (2 << 30) - 1), ["status", "maintenance"])
            # Flag enabled, headroom unknown (None): fail-safe runs maintenance RPC.
            self.assertEqual(run_step(True, None), ["status", "maintenance"])
            # The gate is not reuse-specific: even with reuse_mapped off, a
            # comfortable headroom must not spend a maintenance RPC.
            self.assertEqual(run_step(False, 5 << 30), ["status"])
            self.assertEqual(run_step(False, (2 << 30) - 1),
                             ["status", "maintenance"])

    def test_reuse_mapped_requires_page_locality_env_guard(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_REUSE_MAPPED_UNDER_PRESSURE": "1",
            "KVCACHED_NATIVE_PAGE_LOCALITY": "0",
        }):
            with self.assertRaises(ValueError):
                Scheduler()

        worker_src = ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        tree = ast.parse(worker_src.read_text(encoding="utf-8"))
        worker_cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "NativeElasticWorker"
        )

        class StubBase:
            def init_device(self):
                pass

        worker_ns = dict(
            NPUWorker=StubBase,
            os=os,
            json=json,
            time=time,
            threading=__import__("threading"),
            nullcontext=__import__("contextlib").nullcontext,
            wraps=__import__("functools").wraps,
            torch=NS(),
            native_gate=gate,
            NativeByteAllocation=object,
            NativeMetadataViews=object,
            NativeStorageArena=object,
            dummy_state_owners=lambda *a, **k: (),
            ResidencyOwners=object,
            is_capacity_rejection=lambda _e: False,
            NativeBudget=object,
            NativeBudgetState=object,
        )
        exec(compile(ast.Module(body=[worker_cls], type_ignores=[]),
                     str(worker_src), "exec"), worker_ns)
        worker = object.__new__(worker_ns["NativeElasticWorker"])
        worker.vllm_config = NS(
            model_config=NS(enable_sleep_mode=False),
            scheduler_config=NS(async_scheduling=False),
        )
        worker.use_v2_model_runner = True
        with patch.dict(os.environ, {
            "ENABLE_KVCACHED": "0",
            "KVCACHED_AUTOPATCH": "0",
            "KVCACHED_NATIVE_ALLOW_SLEEP": "0",
            "KVCACHED_NATIVE_PAGE_DENSITY": "0",
            "KVCACHED_NATIVE_REUSE_MAPPED_UNDER_PRESSURE": "1",
            "KVCACHED_NATIVE_PAGE_LOCALITY": "0",
        }):
            with self.assertRaises(ValueError):
                worker.init_device()

    def test_reuse_mapped_dwell_time_and_shrink_wake_guards(self):
        from unittest.mock import patch

        class FakeLocality:
            def __init__(self):
                self.reuse_mapped = False
                self.switches = []

            def set_reuse_mapped(self, enabled):
                enabled = bool(enabled)
                if enabled == self.reuse_mapped:
                    return False
                self.reuse_mapped = enabled
                self.switches.append(enabled)
                return True

        locality = FakeLocality()
        value = self._scheduler(reuse_mapped=True, locality=locality)
        budget = 20 << 30
        now = [100.0]

        with patch.dict(os.environ, {"KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(2 << 30)}), \
             patch.object(time, "monotonic", side_effect=lambda: now[0]):
            # Enter reuse_mapped at t=100.0 (headroom=2 GiB <= 3 GiB).
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (2 << 30)),
            ])
            self.assertTrue(locality.reuse_mapped)

            # High headroom at t=101.0 (< 2.0 s dwell): stays enabled.
            now[0] = 101.0
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (6 << 30)),
            ])
            self.assertTrue(locality.reuse_mapped)

            # High headroom at t=102.0 (>= 2.0 s dwell): exits reuse_mapped.
            now[0] = 102.0
            value._update_gate_telemetry([
                dict(rank=0, budget_bytes=budget, charged_bytes=budget - (6 << 30)),
            ])
            self.assertFalse(locality.reuse_mapped)

            # Re-enter at t=104.0, then verify guards immediately disable within dwell window
            # and clearing the hard block allows immediate re-entry without waiting for dwell.
            for guard_name, guard_patch in (
                ("shrink_request", patch.object(gate, "shrink_request", return_value={"generation": 1})),
                ("shrink_hold", patch.object(gate, "shrink_hold", return_value=True)),
                ("wake_in_progress", patch.object(gate, "wake_in_progress", return_value=True)),
                ("peer_release", None),
            ):
                with self.subTest(guard=guard_name):
                    now[0] += 3.0
                    value._gate_peer_release = False
                    value._update_gate_telemetry([
                        dict(rank=0, budget_bytes=budget, charged_bytes=budget - (2 << 30)),
                    ])
                    self.assertTrue(locality.reuse_mapped)
                    now[0] += 0.1  # inside min_dwell_s=2.0
                    if guard_patch is not None:
                        with guard_patch:
                            self.assertEqual(value._reuse_mapped_blocked(), guard_name)
                            value._sync_reuse_mapped_mode()
                    else:
                        value._gate_peer_release = True
                        self.assertEqual(value._reuse_mapped_blocked(), "peer_release")
                        value._sync_reuse_mapped_mode()
                        value._gate_peer_release = False
                    self.assertFalse(locality.reuse_mapped)
                    self.assertEqual(value._reuse_mapped_switch_ts, 0.0)
                    # Hard block cleared at t + 0.2 (< 2.0 s dwell): re-enters immediately.
                    now[0] += 0.1
                    value._update_gate_telemetry([
                        dict(rank=0, budget_bytes=budget, charged_bytes=budget - (2 << 30)),
                    ])
                    self.assertTrue(locality.reuse_mapped)


class SleepBurstTests(unittest.TestCase):
    def _scheduler(self, *, sleep_burst=True, num_blocks=50, pool_bytes=50_000):
        value = ReuseMappedUnderPressureTests()._scheduler(reuse_mapped=False)
        value._dynamic_seqs = True
        value._gate_rpc = lambda *a, **kw: []
        value._sleep_burst = sleep_burst
        value._shrink_preempted_this_step = False
        value._shrink_needs_preempt_gen = None
        value._shrink_preempt_tried_gen = None
        value._configured_max_num_seqs = 64
        value._dynamic_active_limit = None
        value._dynamic_seq_logged = None
        value._seq_kv_bytes = 1_000
        value._wake_reserve_bytes = 25_000
        value._budget_margin_bytes = 2_000
        value._gate_total_bytes = 92_000
        value._gate_non_kv_bytes = 36_000
        value._gate_mapped_bytes = 28_000
        value._gate_free_bytes = 20_000
        value._gate_active_physical_bytes = 26_000
        value._valve_poll_s = 0.25
        value._gate_telemetry_ts = 0.0
        value._valve_probe_attempt_ts = 0.0
        value._valve_refreshes = 0
        value._valve_refresh_failures = 0
        value.max_num_running_reqs = 64
        value.max_num_active_reqs = 64
        value.vllm_config = NS(parallel_config=NS(world_size=2))
        value.cache_config = NS(kv_cache_memory_bytes=pool_bytes)

        state = {"free_blocks": num_blocks}
        value.kv_cache_manager = NS(
            coordinator=NS(
                single_type_managers=(),
                block_pool=NS(
                    blocks=[],
                    num_gpu_blocks=num_blocks,
                    get_num_free_blocks=lambda: state["free_blocks"],
                    cached_block_hashes_by_block={},
                    free_block_queue=NS(fake_free_list_head=NS(next_free_block=NS())),
                ),
            )
        )
        return value, state

    def test_active_budget_expands_during_sleep_and_snaps_back_when_blocked(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_ADMIT_VALVE": "1",
            "KVCACHED_NATIVE_ADMIT_VALVE_RATIO": "0.85",
            "KVCACHED_NATIVE_ADMIT_CAP": "64",
        }):
            # Baseline without sleep_burst stays at awake_budget (29_000).
            off, state_off = self._scheduler(sleep_burst=False, pool_bytes=48_000)
            off.running = [f"r{i}" for i in range(10)]
            state_off["free_blocks"] = 25
            self.assertEqual(off._awake_budget_bytes(), 29_000)
            self.assertEqual(off._active_budget_bytes(), 29_000)
            off._apply_dynamic_seq_limit()
            self.assertEqual(off.max_num_active_reqs, 10)  # 26k >= 0.85 * 29k = 24.65k

            # With sleep_burst=True and peer asleep (free+mapped-margin = 46_000 <= pool 48_000):
            on, state_on = self._scheduler(sleep_burst=True, pool_bytes=48_000)
            on.running = [f"r{i}" for i in range(10)]
            state_on["free_blocks"] = 25
            self.assertEqual(on._active_budget_bytes(), 46_000)
            on._apply_dynamic_seq_limit()
            self.assertEqual(on.max_num_active_reqs, 64)

            # Capped by kv_cache_memory_bytes when free+mapped-margin exceeds pool size.
            on._gate_free_bytes = 30_000  # 30k + 28k - 2k = 56k > 48k
            self.assertEqual(on._active_budget_bytes(), 48_000)

            # Snaps back immediately to awake_budget when blocked by shrink/wake/peer.
            for guard_name, guard_patch in (
                ("shrink_request", patch.object(gate, "shrink_request", return_value={"generation": 1})),
                ("shrink_hold", patch.object(gate, "shrink_hold", return_value=True)),
                ("wake_in_progress", patch.object(gate, "wake_in_progress", return_value=True)),
                ("peer_release", None),
            ):
                with self.subTest(guard=guard_name):
                    on._gate_peer_release = False
                    if guard_patch is not None:
                        with guard_patch:
                            self.assertEqual(on._active_budget_bytes(), 29_000)
                    else:
                        on._gate_peer_release = True
                        self.assertEqual(on._active_budget_bytes(), 29_000)
                        on._gate_peer_release = False

    def test_preempt_for_shrink_bounds_excess_active_and_defers_shrink_one_step(self):
        from unittest.mock import patch

        # Case 1: Cold-prefix eviction satisfies shrink target -> 0 preemptions, immediate ACK.
        value_ok, state_ok = self._scheduler(sleep_burst=True, num_blocks=50, pool_bytes=50_000)
        value_ok._gate_total_bytes = 100_000
        value_ok._gate_non_kv_bytes = 75_000
        value_ok._wake_reserve_bytes = 4_000
        value_ok._budget_margin_bytes = 1_000
        value_ok._gate_mapped_bytes = 24_000
        value_ok._gate_free_bytes = 20_000
        value_ok._gate_active_physical_bytes = 16_000
        state_ok["free_blocks"] = 34
        value_ok.running = ["r0", "r1", "r2"]

        acks_ok = []
        cold_evicts = []
        value_ok._gate_rpc = lambda method, kwargs=None: [
            dict(rank=r, ok=True,
                 mapped_bytes=16_000 if kwargs.get("block_ids") else 24_000,
                 free_bytes=20_000, total_bytes=100_000, non_kv_bytes=75_000,
                 active_physical_bytes=16_000, reclaimed=4_000,
                 pressure=False, peer_release_pending=False)
            for r in range(2)
        ]
        value_ok._evict_cold_prefixes = lambda limit: cold_evicts.append(limit) or [10]
        value_ok._request_blocks_can_be_freed = lambda req: True
        value_ok._preempt_request = lambda *a, **kw: self.fail("cold eviction sufficed; must not preempt")
        step_out = NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                      new_block_ids_to_zero=(), kv_cache_block_copies=())
        with patch.dict(os.environ, {"KVCACHED_NATIVE_ADMIT_VALVE": "1"}), \
             patch.object(gate, "shrink_request", return_value={"generation": 66, "bytes": 18_000}), \
             patch.object(gate, "ack_shrink", side_effect=lambda g, m, f=None: acks_ok.append((g, m, f))):
            value_ok.schedule(step_out)
            self.assertEqual(len(cold_evicts), 1)
            self.assertEqual(value_ok.running, ["r0", "r1", "r2"])
            self.assertEqual(acks_ok, [(66, 16_000, 20_000)])

        # Case 2: Cold-prefix eviction falls short (mapped_max > target) ->
        # Step T: _apply_shrink_rpc tries cold eviction, sees mapped=24k > target=18k, defers without ACK.
        # Step T+1: _preempt_for_shrink preempts r5, r4, freezes admission, defers _apply_shrink_rpc 1 step.
        # Step T+2: workers report mapped=16k <= 18k -> _apply_shrink_rpc reclaims & ACKs cleanly.
        value, state = self._scheduler(sleep_burst=True, num_blocks=50, pool_bytes=50_000)
        # awake_budget = 100k - 75k - 4k - 1k = 20_000; 0.85 * 20k = 17_000
        value._gate_total_bytes = 100_000
        value._gate_non_kv_bytes = 75_000
        value._wake_reserve_bytes = 4_000
        value._budget_margin_bytes = 1_000
        value._gate_mapped_bytes = 24_000
        value._gate_free_bytes = 15_000
        value._gate_active_physical_bytes = 24_000
        state["free_blocks"] = 26  # logical = 24_000
        # Cheapest-victim policy: r5 has the least computed work, then r4.
        value.running = [NS(name=f"r{i}", num_computed_tokens=(5 - i) * 100)
                         for i in range(6)]

        preempted = []
        acks = []
        rpc_actions = []

        def rpc(method, kwargs=None):
            rpc_actions.append(kwargs["action"])
            return [
                dict(rank=r, ok=True, mapped_bytes=value._gate_mapped_bytes,
                     free_bytes=value._gate_free_bytes, total_bytes=100_000,
                     non_kv_bytes=75_000,
                     active_physical_bytes=value._gate_active_physical_bytes,
                     reclaimed=0, pressure=False, peer_release_pending=False)
                for r in range(2)
            ]

        value._gate_rpc = rpc
        value._evict_cold_prefixes = lambda limit: []
        value._request_blocks_can_be_freed = lambda req: True
        value._preempt_request = lambda req, ts, **kw: (
            preempted.append(req.name),
            state.__setitem__("free_blocks", state["free_blocks"] + 4),
        )

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_ADMIT_VALVE": "1",
            "KVCACHED_NATIVE_ADMIT_VALVE_RATIO": "0.85",
            "KVCACHED_NATIVE_ADMIT_CAP": "64",
        }), patch.object(gate, "shrink_request", return_value={"generation": 77, "bytes": 18_000}), \
             patch.object(gate, "ack_shrink", side_effect=lambda g, m, f=None: acks.append((g, m, f))):
            # Step T: _preempt_for_shrink does NOT fire eagerly; _apply_shrink_rpc runs first,
            # finds no cold prefixes left and mapped 24k > 18k -> sets _shrink_needs_preempt_gen=77 without ACK.
            value.schedule(step_out)
            self.assertEqual(preempted, [])
            self.assertEqual(value._shrink_needs_preempt_gen, 77)
            self.assertEqual(acks, [])

            # Step T+1: _preempt_for_shrink preempts r5, r4 (down to 16k), freezes admission,
            # clears _shrink_needs_preempt_gen, and defers _apply_shrink_rpc 1 step so ownership ships first.
            rpc_actions.clear()
            value.schedule(step_out)
            self.assertEqual(preempted, ["r5", "r4"])
            self.assertEqual([req.name for req in value.running],
                             ["r0", "r1", "r2", "r3"])
            self.assertEqual(value.max_num_active_reqs, 4)
            self.assertIsNone(value._shrink_needs_preempt_gen)
            self.assertEqual(acks, [])
            self.assertEqual(rpc_actions, ["status"])

            # Step T+2: workers now report mapped=16k, active=16k -> _apply_shrink_rpc reclaims & ACKs.
            value._gate_mapped_bytes = 16_000
            value._gate_active_physical_bytes = 16_000
            value.schedule(step_out)
            self.assertEqual(preempted, ["r5", "r4"])
            self.assertEqual(acks, [(77, 16_000, 15_000)])

    def test_burst_active_cap_leaves_room_for_warm_prefixes(self):
        from unittest.mock import patch

        value, _ = self._scheduler(sleep_burst=True)
        value._sleep_burst = True
        value._reuse_mapped_blocked = lambda: None
        value._awake_budget_bytes = lambda: 25 << 30
        value.cache_config = NS(kv_cache_memory_bytes=48 << 30)
        value._device_budget_inputs = lambda: (
            100 << 30, 20 << 30, 10 << 30, 40 << 30)
        with patch.dict(os.environ, {}):
            os.environ.pop('KVCACHED_NATIVE_BURST_ACTIVE_CAP_BYTES', None)
            self.assertEqual(value._active_budget_bytes(), 48 << 30)
        with patch.dict(os.environ, {
                'KVCACHED_NATIVE_BURST_ACTIVE_CAP_BYTES': str(30 << 30)}):
            self.assertEqual(value._active_budget_bytes(), 30 << 30)

    def test_default_budget_margin_is_2gib_and_valve_ratio_is_085(self):
        from unittest.mock import patch

        env = {
            "KVCACHED_NATIVE_DYNAMIC_SEQS": "1",
            "KVCACHED_NATIVE_RESTORE_GATE": "0",
        }
        with patch.dict(os.environ, env):
            for key in ("KVCACHED_NATIVE_BUDGET_MARGIN_BYTES",
                        "KVCACHED_NATIVE_ADMIT_VALVE_RATIO",
                        "KVCACHED_NATIVE_PAGE_LOCALITY",
                        "KVCACHED_NATIVE_REUSE_MAPPED_UNDER_PRESSURE",
                        "KVCACHED_NATIVE_OWNERSHIP_DIFF",
                        "KVCACHED_NATIVE_CAPACITY"):
                os.environ.pop(key, None)
            value = Scheduler()
            self.assertEqual(value._budget_margin_bytes, 2 << 30)
            value._gate_rpc = lambda *a, **kw: []
            value._configured_max_num_seqs = 64
            value.max_num_running_reqs = 64
            value.max_num_active_reqs = 64
            value._seq_kv_bytes = 256 << 20
            value._wake_reserve_bytes = 30 << 30
            value._gate_total_bytes = 100 << 30
            value._gate_non_kv_bytes = 20 << 30
            value._gate_mapped_bytes = 20 << 30
            value._gate_free_bytes = 20 << 30
            value._gate_active_physical_bytes = None
            value.cache_config = NS(kv_cache_memory_bytes=48 << 30)
            blocks = {"free": 100}
            value.kv_cache_manager = NS(coordinator=NS(
                single_type_managers=(),
                block_pool=NS(blocks=[], num_gpu_blocks=100,
                              get_num_free_blocks=lambda: blocks["free"]),
            ))
            value.running = ["r0", "r1"]
            awake = value._awake_budget_bytes()
            self.assertEqual(awake, (50 << 30) - (2 << 30))
            with patch.dict(os.environ, {"KVCACHED_NATIVE_ADMIT_VALVE": "1",
                                         "KVCACHED_NATIVE_ADMIT_CAP": "64"}):
                os.environ.pop("KVCACHED_NATIVE_ADMIT_VALVE_RATIO", None)
                # 80% of awake ceiling stays open under the 0.85 default ratio.
                value._gate_active_physical_bytes = int(awake * 0.80)
                blocks["free"] = 100
                value._apply_dynamic_seq_limit()
                self.assertEqual(value._dynamic_active_limit, 64)
                # 86% closes the valve to running length.
                value._gate_active_physical_bytes = int(awake * 0.86)
                value._apply_dynamic_seq_limit()
                self.assertEqual(value._dynamic_active_limit, 2)

    def test_burst_active_cap_uses_logical_kv_not_physical_amplification(self):
        from unittest.mock import patch

        value, state = self._scheduler(
            sleep_burst=True, num_blocks=48, pool_bytes=48 << 30)
        value._reuse_mapped_blocked = lambda: None
        value._awake_budget_bytes = lambda: 25 << 30
        value._budget_margin_bytes = 512 << 20
        value._device_budget_inputs = lambda: (
            100 << 30, 20 << 30, 10 << 30, 40 << 30)
        self.assertEqual(value._uncapped_active_budget_bytes(), 48 << 30)

        with patch.dict(os.environ, {
                "KVCACHED_NATIVE_BURST_ACTIVE_CAP_BYTES": str(30 << 30)}):
            # 28 GiB logical active + 34 GiB physical amplification: must NOT block
            # against 30 GiB or 30 * 0.85, because uncapped HBM ceiling is 48 * 0.85.
            state["free_blocks"] = 20  # 28 GiB logical active
            value._gate_active_physical_bytes = 34 << 30
            self.assertFalse(value._admit_valve_blocked(0.85))

            # 30 GiB logical active hits the exact logical cap.
            state["free_blocks"] = 18  # 30 GiB logical active
            self.assertTrue(value._admit_valve_blocked(0.85))

            # Low logical active (20 GiB) but 46 GiB physical active (>= 48 * 0.85)
            # still trips the physical HBM safety ceiling.
            state["free_blocks"] = 28  # 20 GiB logical active
            value._gate_active_physical_bytes = 46 << 30
            self.assertTrue(value._admit_valve_blocked(0.85))

    def test_shrink_allows_bounded_preempt_rounds_per_generation(self):
        from unittest.mock import patch

        value, state = self._scheduler(sleep_burst=True, num_blocks=50,
                                       pool_bytes=50_000)
        value._gate_total_bytes = 100_000
        value._gate_non_kv_bytes = 75_000
        value._wake_reserve_bytes = 4_000
        value._budget_margin_bytes = 1_000
        value._gate_mapped_bytes = 24_000
        value._gate_free_bytes = 15_000
        value._gate_active_physical_bytes = 24_000
        state["free_blocks"] = 26
        value.running = [NS(name=f"r{i}", num_computed_tokens=100)
                         for i in range(4)]
        value._request_blocks_can_be_freed = lambda req: True
        value._evict_cold_prefixes = lambda limit: []
        value._gate_rpc = lambda method, kwargs=None: [
            dict(rank=r, ok=True, mapped_bytes=24_000, free_bytes=15_000,
                 total_bytes=100_000, non_kv_bytes=75_000,
                 active_physical_bytes=24_000, reclaimed=0,
                 pressure=False, peer_release_pending=False)
            for r in range(2)]
        acks = []
        rows = [dict(shrink={'generation': 99, 'bytes': 18_000})]
        with patch.dict(os.environ, {
                'KVCACHED_NATIVE_SHRINK_PREEMPT_ROUNDS': '3'}), \
             patch.object(gate, 'ack_shrink',
                          side_effect=lambda g, m, f=None: acks.append(g)):
            for _ in range(3):
                value._apply_shrink_rpc(rows[0]['shrink'])
                self.assertEqual(value._shrink_needs_preempt_gen, 99)
                self.assertEqual(acks, [])
            # Fourth call exhausts the bounded rounds and must ACK so the
            # waking peer is never starved.
            value._apply_shrink_rpc(rows[0]['shrink'])
            self.assertEqual(acks, [99])
            self.assertIsNone(value._shrink_needs_preempt_gen)

    def test_preempt_stops_at_mapped_deficit_not_awake_ratio(self):
        from unittest.mock import patch

        value, state = self._scheduler(sleep_burst=True, num_blocks=50,
                                       pool_bytes=50_000)
        value._gate_total_bytes = 100_000
        value._gate_non_kv_bytes = 75_000
        value._wake_reserve_bytes = 4_000
        value._budget_margin_bytes = 1_000
        value._gate_mapped_bytes = 25_000
        value._gate_free_bytes = 10_000
        value._gate_active_physical_bytes = 24_000
        state["free_blocks"] = 26  # logical active = 24_000
        value.running = [NS(name=f"r{i}", num_computed_tokens=(5 - i) * 100)
                         for i in range(6)]
        value._shrink_needs_preempt_gen = 88
        preempted = []
        value._gate_rpc = lambda method, kwargs=None: [
            dict(rank=r, ok=True, mapped_bytes=25_000, free_bytes=10_000,
                 total_bytes=100_000, non_kv_bytes=75_000,
                 active_physical_bytes=24_000, reclaimed=0,
                 pressure=False, peer_release_pending=False)
            for r in range(2)]
        value._evict_cold_prefixes = lambda limit: []
        value._request_blocks_can_be_freed = lambda req: True
        value._preempt_request = lambda req, ts, **kw: (
            preempted.append(req.name),
            state.__setitem__("free_blocks", state["free_blocks"] + 4))
        step_out = NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                      new_block_ids_to_zero=(), kv_cache_block_copies=())
        with patch.dict(os.environ, {"KVCACHED_NATIVE_ADMIT_VALVE": "1"}), \
             patch.object(gate, "shrink_request",
                          return_value={"generation": 88, "bytes": 24_000}):
            value.schedule(step_out)
        # mapped deficit is only 1_000 bytes; one 4_000-byte victim is enough,
        # so the awake * 0.85 target (17_000) must not drive a second one.
        self.assertEqual(preempted, ["r5"])
        self.assertTrue(value._shrink_preempted_this_step)

    def test_preempt_for_shrink_keeps_last_running_and_nonfreeable_never_deadlocks(self):
        from unittest.mock import patch

        value, state = self._scheduler(sleep_burst=True, num_blocks=50, pool_bytes=50_000)
        value._gate_total_bytes = 100_000
        value._gate_non_kv_bytes = 75_000
        value._wake_reserve_bytes = 4_000
        value._budget_margin_bytes = 1_000
        value._gate_mapped_bytes = 24_000
        value._gate_free_bytes = 15_000
        value._gate_active_physical_bytes = 24_000
        state["free_blocks"] = 26
        value.running = ["r0"]  # Only 1 request left: cannot preempt.

        acks = []
        value._gate_rpc = lambda method, kwargs=None: [
            dict(rank=r, ok=True, mapped_bytes=24_000, free_bytes=15_000,
                 total_bytes=100_000, non_kv_bytes=75_000,
                 active_physical_bytes=24_000, reclaimed=0)
            for r in range(2)
        ]
        value._evict_cold_prefixes = lambda limit: []
        value._request_blocks_can_be_freed = lambda req: True
        value._preempt_request = lambda *a, **kw: self.fail("must not preempt last request")

        step_out = NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                      new_block_ids_to_zero=(), kv_cache_block_copies=())
        with patch.dict(os.environ, {"KVCACHED_NATIVE_ADMIT_VALVE": "1"}), \
             patch.object(gate, "shrink_request", return_value={"generation": 88, "bytes": 18_000}), \
             patch.object(gate, "ack_shrink", side_effect=lambda g, m, f=None: acks.append((g, m, f))):
            value.schedule(step_out)
            self.assertEqual(value.running, ["r0"])
            self.assertEqual(acks, [(88, 24_000, 15_000)])

            # Non-freeable victim with >1 running requests also must ACK immediately without deadlock.
            value.running = ["r0", "r1"]
            value._request_blocks_can_be_freed = lambda req: False
            value.schedule(step_out)
            self.assertEqual(value.running, ["r0", "r1"])
            self.assertEqual(acks, [(88, 24_000, 15_000), (88, 24_000, 15_000)])


class SharedHeadroomProtectionTests(unittest.TestCase):
    def test_reserve_enforces_shared_headroom_floor_regardless_of_pool_or_low_env(self):
        from unittest.mock import patch

        value = ReuseMappedUnderPressureTests()._scheduler(reuse_mapped=False)
        value._gate_total_bytes = 96 << 30
        value._gate_non_kv_bytes = 24 << 30
        value._wake_reserve_bytes = 39 << 30
        value._budget_margin_bytes = 2 << 30
        # R26 regression: pool (31 GiB) > awake estimate, but reserve must stay >= floor (512 MiB).
        value.cache_config = NS(kv_cache_memory_bytes=32 << 30)
        with patch.dict(os.environ, {"KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(2 << 30)}):
            self.assertEqual(value._maintenance_reserve_bytes(), 2 << 30)
        # R25 regression: GROWTH_HEADROOM_BYTES=256 MiB cannot drop reserve below 512 MiB floor.
        with patch.dict(os.environ, {"KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(256 << 20)}):
            self.assertEqual(value._maintenance_reserve_bytes(), 512 << 20)

    def test_dynamic_admission_gates_on_shared_headroom_floor_and_reopens(self):
        from unittest.mock import patch

        value, _ = SleepBurstTests()._scheduler(
            sleep_burst=False, num_blocks=100, pool_bytes=40 << 30)
        value._gate_total_bytes = 96 << 30
        value._gate_non_kv_bytes = 20 << 30
        value._wake_reserve_bytes = 20 << 30
        value._budget_margin_bytes = 2 << 30
        value._seq_kv_bytes = 512 << 20
        value._configured_max_num_seqs = 64
        value.running = ["r0", "r1", "r2"]

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_ADMIT_VALVE": "0",
            "KVCACHED_NATIVE_SHARED_HEADROOM_FLOOR_BYTES": str(512 << 20),
        }):
            value._gate_budget_bytes = 38 << 30
            value._gate_headroom_bytes = 300 << 20  # < 512 MiB floor
            value._apply_dynamic_seq_limit()
            self.assertEqual(value._dynamic_active_limit, 3)

            value._gate_headroom_bytes = 600 << 20  # >= 512 MiB floor
            value._apply_dynamic_seq_limit()
            self.assertEqual(value._dynamic_active_limit, 64)

    def test_idle_path_uses_headroom_gate_deficit_limit_and_logs_event(self):
        import contextlib
        import io
        from unittest.mock import patch

        value = ReuseMappedUnderPressureTests()._scheduler(reuse_mapped=False)
        value.kv_cache_manager = NS(
            coordinator=NS(
                single_type_managers=(),
                block_pool=NS(blocks=[], num_gpu_blocks=100),
            )
        )
        value.cache_config = NS(kv_cache_memory_bytes=100 << 20)  # 1 MiB/block
        headroom = [2 << 30]
        evicted_limits = []

        def rpc(method, kwargs=None):
            return [dict(rank=0, ok=True, pressure=True,
                         peer_release_pending=False, reclaimed=0,
                         budget_bytes=20 << 30,
                         charged_bytes=(20 << 30) - headroom[0])]

        value._gate_rpc = rpc
        value._evict_cold_prefixes = lambda limit: (
            evicted_limits.append(limit) or ([1, 2, 3] if limit else []))
        step_idle = NS(total_num_scheduled_tokens=0, scheduled_new_reqs=(),
                       new_block_ids_to_zero=(), kv_cache_block_copies=())

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(1 << 30),
            "KVCACHED_NATIVE_SHARED_HEADROOM_FLOOR_BYTES": str(512 << 20),
        }):
            # headroom (2 GiB) >= reserve (1 GiB): skip _release_cold_prefix even when pressure=True.
            value.schedule(step_idle)
            self.assertEqual(evicted_limits, [])

            # headroom (1 GiB - 3 MiB) < reserve (1 GiB): evict deficit = 3 blocks and log.
            headroom[0] = (1 << 30) - (3 << 20)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                value.schedule(step_idle)
            self.assertEqual(evicted_limits, [3])
            self.assertIn("KVCACHED_NATIVE_IDLE_EVICT", buf.getvalue())

    def test_busy_path_triggers_immediate_maintenance_on_floor_step_or_emergency(self):
        import contextlib
        import io
        from unittest.mock import patch

        def setup(initial_headroom):
            value = ReuseMappedUnderPressureTests()._scheduler(reuse_mapped=False)
            value._kvcached_epoch = 5  # between probe epochs (16)
            value._gate_probe_epochs = 16
            value.kv_cache_manager = NS(
                coordinator=NS(
                    single_type_managers=(),
                    block_pool=NS(blocks=[], num_gpu_blocks=100),
                )
            )
            value.cache_config = NS(kv_cache_memory_bytes=100 << 20)  # 1 MiB/block
            value._gate_budget_bytes = 20 << 30
            value._gate_headroom_bytes = initial_headroom
            actions = []

            def rpc(method, kwargs=None):
                actions.append(kwargs["action"])
                hr = value._gate_headroom_bytes if value._gate_headroom_bytes is not None else (2 << 30)
                return [dict(rank=0, ok=True, pressure=(kwargs["action"] == "status"),
                             peer_release_pending=False, reclaimed=(1 << 30) if kwargs["action"] == "maintenance" else 0,
                             budget_bytes=20 << 30, charged_bytes=(20 << 30) - hr)]

            value._gate_rpc = rpc
            value._evict_cold_prefixes = lambda limit: []
            return value, actions

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES": str(1 << 30),
            "KVCACHED_NATIVE_SHARED_HEADROOM_FLOOR_BYTES": str(512 << 20),
        }):
            # 1) Headroom below 512 MiB floor -> triggers immediately even at epoch=5.
            v1, a1 = setup(300 << 20)
            v1.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                           new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(a1[:2], ["status", "maintenance"])

            # 2) Comfortable headroom (600 MiB >= 512 MiB), but new blocks (700 * 1 MiB) > 600 MiB.
            v2, a2 = setup(600 << 20)
            v2.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                           new_block_ids_to_zero=list(range(700)), kv_cache_block_copies=()))
            self.assertEqual(a2[:2], ["status", "maintenance"])

            # 3) Explicit capacity_exhausted notification -> immediate emergency maintenance + log.
            v3, a3 = setup(2 << 30)
            v3.note_capacity_exhausted()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                v3.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                               new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(a3[:2], ["status", "maintenance"])
            self.assertFalse(v3._emergency_maintain_pending)
            self.assertIn("KVCACHED_NATIVE_EMERGENCY_MAINTENANCE", buf.getvalue())


class SemanticEvictionTests(unittest.TestCase):
    def _scheduler_with_pool(self, num_blocks=10):
        value = ReuseMappedUnderPressureTests()._scheduler(reuse_mapped=False)
        value._prefix_value = None
        value._tp_l2_enabled = False
        blocks = [NS(block_id=i, is_null=(i == 0), ref_cnt=0,
                     block_hash=(None if i == 0 else f"h{i}"))
                  for i in range(num_blocks)]
        queue = _LinkedQueue(blocks[1:])
        req_blocks = {}
        value.kv_cache_manager = NS(
            coordinator=NS(
                single_type_managers=(),
                block_pool=NS(
                    blocks=blocks,
                    free_block_queue=queue,
                    cached_block_hashes_by_block={},
                    _reuse_watchers=set(),
                    num_gpu_blocks=num_blocks,
                    evict_blocks=lambda ids: [
                        setattr(blocks[i], "block_hash", None) for i in ids],
                ),
            ),
            get_blocks=lambda rid: req_blocks.get(rid, ()),
        )
        return value, blocks, req_blocks

    def test_finish_reason_classification_marks_ttl_and_finished_and_orders_eviction(self):
        from unittest.mock import patch

        clock = NS(now=100.0)
        value, _blocks, req_blocks = self._scheduler_with_pool(num_blocks=8)
        value._semantic_clock_fn = lambda: clock.now
        value._semantic_finished_blocks = set()
        value._semantic_ttl_pins = {}
        value._semantic_marked_reqs = {}
        req_blocks["req_tool"] = [1, 2]
        req_blocks["req_done"] = [5, 6]
        # Free order (oldest -> newest): 1..7 (all cached, blocks 3,4 are plain cold).
        value.running = [
            NS(request_id="req_tool", finish_reason=None, stop_reason=None),
            NS(request_id="req_done", finish_reason=None, stop_reason=None),
        ]
        value.waiting = []

        def fake_update(sched_out, runner_out):
            # Both finish in this step and leave running.
            value.running = []
            return {0: NS(outputs=[
                NS(request_id="req_tool", finish_reason="tool_calls", stop_reason=None),
                NS(request_id="req_done", finish_reason="stop", stop_reason=None),
            ])}

        with patch.dict(os.environ, {
                "KVCACHED_NATIVE_SEMANTIC_EVICT": "1",
                "KVCACHED_NATIVE_SEMANTIC_TTL_S": "5.0",
        }), patch.object(StubScheduler, "update_from_output", side_effect=fake_update):
            value.update_from_output(None, None)
            # finish_requests must NOT overwrite req_tool's TTL pin with finished.
            value.finish_requests(["req_tool", "req_done"], None)

            self.assertEqual(value._semantic_finished_blocks, {5, 6})
            self.assertEqual(set(value._semantic_ttl_pins), {1, 2})

            # Evict 4 blocks: finished {5, 6} first, then cold {3, 4}; TTL {1, 2} stay intact.
            evicted = value._evict_cold_prefixes(limit=4)
            self.assertEqual(set(evicted), {5, 6, 3, 4})
            self.assertEqual(set(value._semantic_ttl_pins), {1, 2})

            # Once TTL expires (106.0 > 105.0), {1, 2} lazily demote and can be evicted.
            clock.now = 106.0
            evicted_after = value._evict_cold_prefixes(limit=2)
            self.assertEqual(set(evicted_after), {1, 2})
            self.assertEqual(value._semantic_ttl_pins, {})


class HotAdmitTests(unittest.TestCase):
    def _scheduler(self):
        value, _state = SleepBurstTests()._scheduler(
            sleep_burst=False, num_blocks=100, pool_bytes=40 << 30)
        value._gate_total_bytes = 96 << 30
        value._gate_non_kv_bytes = 20 << 30
        value._wake_reserve_bytes = 39 << 30
        value._budget_margin_bytes = 2 << 30
        value._seq_kv_bytes = 512 << 20
        value._configured_max_num_seqs = 64
        value._gate_active_physical_bytes = 34 << 30  # >= 0.85 * 35GiB -> valve blocked
        value.cache_config = NS(block_size=128)
        return value

    def test_hot_admit_8_2_ratio_and_starvation_promotion(self):
        from collections import deque
        from unittest.mock import patch

        clock = NS(now=100.0)
        value = self._scheduler()
        value._semantic_clock_fn = lambda: clock.now
        value._admit_hot_streak = 0
        value.running = []

        def req(rid, hit_tokens, total_tokens=1024, arrival=99.0):
            return NS(request_id=rid, num_prompt_tokens=total_tokens,
                      num_computed_tokens=hit_tokens, arrival_time=arrival)

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_HOT_ADMIT": "1",
            "KVCACHED_NATIVE_HOT_ADMIT_RATIO": "4",
            "KVCACHED_NATIVE_HOT_ADMIT_MAX_WAIT_S": "15.0",
            "KVCACHED_NATIVE_HOT_ADMIT_MIN_HIT_RATIO": "0.5",
        }):
            # 1) Cold arrives before 5 hot requests -> hot gets promoted up to quota (4),
            #    then cold slots in after 4 hot (8:2 ratio = 4:1).
            value.waiting = deque([
                req("cold0", 0),
                req("hot1", 896),
                req("hot2", 896),
                req("hot3", 896),
                req("hot4", 896),
                req("hot5", 896),
            ])
            value._reorder_waiting_for_hot_admit()
            self.assertEqual(
                [r.request_id for r in value.waiting],
                ["hot1", "hot2", "hot3", "hot4", "cold0", "hot5"])

            # Simulate admitting first 4 hot requests across steps -> streak hits 4.
            value._update_hot_admit_streak(NS(scheduled_new_reqs=[
                NS(req_id="hot1"), NS(req_id="hot2"),
                NS(req_id="hot3"), NS(req_id="hot4"),
            ]))
            self.assertEqual(value._admit_hot_streak, 4)

            # Next step: cold0 + new hot6 -> because streak == 4, cold0 must go FIRST.
            value.waiting = deque([req("hot5", 896), req("cold0", 0)])
            value._reorder_waiting_for_hot_admit()
            self.assertEqual(
                [r.request_id for r in value.waiting],
                ["cold0", "hot5"])
            value._update_hot_admit_streak(NS(scheduled_new_reqs=[NS(req_id="cold0")]))
            self.assertEqual(value._admit_hot_streak, 0)

            # 2) Starvation protection: cold request waiting >= 15s jumps ahead of hot!
            clock.now = 120.0
            value.waiting = deque([
                req("hot_new", 896, arrival=119.0),
                req("cold_starved", 0, arrival=100.0),
            ])
            value._reorder_waiting_for_hot_admit()
            self.assertEqual(
                [r.request_id for r in value.waiting],
                ["cold_starved", "hot_new"])

    def test_soft_admit_valve_allows_plus_one_for_hot_head_but_hard_floor_blocks(self):
        from collections import deque
        from unittest.mock import patch

        value = self._scheduler()
        value._semantic_clock_fn = lambda: 100.0
        value.running = ["r0", "r1", "r2"]

        with patch.dict(os.environ, {
            "KVCACHED_NATIVE_HOT_ADMIT": "1",
            "KVCACHED_NATIVE_ADMIT_VALVE": "1",
            "KVCACHED_NATIVE_ADMIT_VALVE_RATIO": "0.85",
            "KVCACHED_NATIVE_HOT_ADMIT_VALVE_MAX_NEW_BLOCKS": "4",
            "KVCACHED_NATIVE_SHARED_HEADROOM_FLOOR_BYTES": str(512 << 20),
        }):
            # Head is hot with only 1 new block needed (<= 4) -> +1 bypass (3 -> 4).
            value.waiting = deque([NS(
                request_id="hot1", num_prompt_tokens=1024,
                num_computed_tokens=896, arrival_time=99.0)])
            value._gate_headroom_bytes = 2 << 30
            value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                              new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(value.max_num_active_reqs, 4)

            # Hard headroom floor breach (< 512 MiB) -> strictly clamp to len(running) = 3.
            value._gate_headroom_bytes = 128 << 20
            value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                              new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(value.max_num_active_reqs, 3)

            # Cold head -> soft valve blocks at len(running) = 3 even with healthy headroom.
            value._gate_headroom_bytes = 2 << 30
            value.waiting = deque([NS(
                request_id="cold1", num_prompt_tokens=1024,
                num_computed_tokens=0, arrival_time=99.0)])
            value.schedule(NS(total_num_scheduled_tokens=4, scheduled_new_reqs=(),
                              new_block_ids_to_zero=(), kv_cache_block_copies=()))
            self.assertEqual(value.max_num_active_reqs, 3)


class AsyncSchedulingResidencyTests(unittest.TestCase):
    def tearDown(self):
        gate.clear()

    def test_inflight_async_execution_fence_protects_pages_until_completed(self):
        residency = load("residency_async_under_test", "kvcached/residency.py")
        layout = residency.Layout(
            [residency.Storage("s", 16, 4)],
            [residency.BlockSpan("s", 0, 0, 1, 1, 16)],
        )
        owners = residency.ResidencyOwners(layout)
        # Step 9: block 1 is an active request (page 0); block 5 is cold prefix (page 4).
        owners.replace({"requests": [(0, 1)], "prefix": [(0, 5)]})
        rev_before = owners.revision

        # Extract worker's _execute_with_residency helper logic for delta drop fencing.
        worker_src = ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        worker_mod = ast.parse(worker_src.read_text(encoding="utf-8"))
        exec_fn = next(
            node for node in ast.walk(worker_mod)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_execute_with_residency"
        )
        rec_fn = next(
            node for node in ast.walk(worker_mod)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_record_async_execution"
        )
        # Run via a minimal worker stub exercising the real _execute_with_residency.
        done = [False]
        transitions = []

        class RecordingArena:
            residency = NS(poisoned=False)

            def ensure(self, required):
                transitions.append(dict(required))
                return 0

            def transition(self, required):
                transitions.append(dict(required))
                return dict(reclaimed_bytes=4 if not required["s"] else 0, grown_bytes=0)

            def reclaim_unowned(self, required, limit_bytes):
                transitions.append(dict(required))
                return 4 if 4 not in required["s"] else 0

        class BaseWorker:
            def execute_model(self, sched_out):
                return "ok"

        class TestWorker(BaseWorker):
            pass

        scope = dict(
            json=json,
            os=os,
            time=time,
            native_gate=gate,
            super=lambda _cls=TestWorker, _obj=None: BaseWorker(),
        )
        exec(compile(ast.Module(body=[rec_fn, exec_fn], type_ignores=[]),
                     str(worker_src), "exec"), scope)
        TestWorker._record_async_execution = scope["_record_async_execution"]
        TestWorker._execute_with_residency = scope["_execute_with_residency"]

        arena = RecordingArena()
        gate.install(arena, owners)
        worker = TestWorker()
        worker.rank = 0
        worker.native_arena = arena
        worker.native_owners = owners
        worker.native_epoch = 9
        worker.native_steps = 9
        worker.native_mapped_revision = rev_before
        worker.native_capacity_enabled = False
        worker.native_elastic = False
        worker.native_async_scheduling = True
        worker._trace_residency = lambda *a, **kw: None
        worker._create_execution_fence = lambda: (lambda: done[0])

        # 1) Quiet decode step (empty delta): must NOT register an execution fence
        #    or bump owners.revision (preserves incremental fast path).
        quiet_out = NS(
            total_num_scheduled_tokens=1,
            kvcached_ownership=NS(
                version=2, epoch=10, base_epoch=9,
                num_groups=1, num_blocks=16,
                added={}, removed={}, hashes=None,
            ),
        )
        self.assertEqual(worker._execute_with_residency(quiet_out), "ok")
        self.assertEqual(owners._executions, {})
        self.assertEqual(owners.revision, rev_before)

        # 2) Step 11 drops active request block 1 -> registers async-drop-11 fence
        #    protecting ONLY the dropped protected block (not cold prefix block 5).
        drop_out = NS(
            total_num_scheduled_tokens=1,
            kvcached_ownership=NS(
                version=2, epoch=11, base_epoch=10,
                num_groups=1, num_blocks=16,
                added={}, removed={"requests": [(0, 1)]}, hashes=None,
            ),
        )
        self.assertEqual(worker._execute_with_residency(drop_out), "ok")
        self.assertIn("async-drop-11", owners._executions)
        self.assertEqual(owners._executions["async-drop-11"][0], frozenset({(0, 1)}))

        # While step 11 drop fence is incomplete, page 0 (block 1) MUST stay required,
        # while excluding cold prefix block 5 drops page 4 immediately.
        # However, active_physical_bytes() must NOT charge transient async-drop-*
        # fences as live active KV (avoids inflating admission/REUSE_MAPPED watermarks).
        arena.residency = NS(poisoned=False, storages={"s": NS(page_bytes=4)})
        self.assertEqual(gate.active_physical_bytes(), 0)
        other_done = [False]
        owners.begin_execution("other-exec", ((0, 1),), lambda: other_done[0])
        self.assertEqual(gate.active_physical_bytes(), 4)
        other_done[0] = True
        owners.collect_completed()
        self.assertEqual(gate.active_physical_bytes(), 0)
        gate.reclaim_excluding([1, 5])
        self.assertEqual(transitions[-1]["s"], frozenset({0}))

        gate.reclaim_idle()
        self.assertEqual(transitions[-1]["s"], frozenset({0, 4}))

        # Once the NPU event completes, reclaim_idle collects the fence and
        # retires page 0 immediately (leaving only page 4 for prefix block 5).
        done[0] = True
        gate.reclaim_idle()
        self.assertEqual(transitions[-1]["s"], frozenset({4}))
        self.assertNotIn("async-drop-11", owners._executions)

        # 3) Elastic fast path (rebuild=False): must still call _maybe_publish_gate_shm
        #    so SHM telemetry never goes stale during long quiet decode stretches.
        pub_calls = []
        elastic_calls = []
        worker.native_elastic = True
        worker.native_mapped_revision = owners.revision
        worker._maybe_publish_gate_shm = lambda: pub_calls.append(1)
        worker._elastic_residency = lambda *a, **kw: elastic_calls.append(1)
        quiet_elastic = NS(
            total_num_scheduled_tokens=1,
            kvcached_ownership=NS(
                version=2, epoch=12, base_epoch=11,
                num_groups=1, num_blocks=16,
                added={}, removed={}, hashes=None,
            ),
        )
        self.assertEqual(worker._execute_with_residency(quiet_elastic), "ok")
        self.assertEqual(elastic_calls, [])
        self.assertEqual(pub_calls, [1])

    def test_elastic_residency_capacity_exhausted_drains_async_drop_fence(self):
        """On capacity_exhausted in async mode, _elastic_residency fences,
        collects completed async-drop executions, recomputes required pages,
        and retries ensure without deadlocking on stale dropped pages."""
        residency = load("residency_async_under_test", "kvcached/residency.py")
        layout = residency.Layout(
            [residency.Storage("s", 16, 4)],
            [residency.BlockSpan("s", 0, 0, 1, 1, 16)],
        )
        owners = residency.ResidencyOwners(layout)
        # Active block 5 (page 4) + dropped block 1 (page 0) held only by async-drop fence.
        owners.replace({"requests": [(0, 5)]})
        done = [False]
        owners.begin_execution("async-drop-11", ((0, 1),), lambda: done[0])

        worker_src = ROOT / "kvcached/integration/vllm/ascend_generic_worker.py"
        tree = ast.parse(worker_src.read_text(encoding="utf-8"))
        elastic_fn = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_elastic_residency"
        )

        class TestWorker:
            pass

        scope = dict(
            os=os,
            time=time,
            native_gate=gate,
            is_capacity_rejection=lambda err: "capacity_exhausted" in str(err),
        )
        exec(compile(ast.Module(body=[elastic_fn], type_ignores=[]),
                     str(worker_src), "exec"), scope)
        TestWorker._elastic_residency = scope["_elastic_residency"]

        ensure_calls = []
        transition_calls = []

        class RetryingArena:
            def __init__(self):
                self.residency = NS(
                    poisoned=False,
                    mapped={"s": set()},
                    uninitialized={"s": set()},
                    storages={"s": NS(page_bytes=4 << 20)},
                )

            def ensure(self, required):
                ensure_calls.append(frozenset(required["s"]))
                if 0 in required["s"]:
                    raise RuntimeError("capacity_exhausted: shared KV budget would be exceeded")
                self.residency.mapped["s"] = set(required["s"])
                return 4 << 20

            def transition(self, required):
                transition_calls.append(frozenset(required["s"]))
                self.residency.mapped["s"] &= set(required["s"])
                return dict(reclaimed_bytes=4 << 20)

        arena = RetryingArena()
        gate.install(arena, owners)
        worker = TestWorker()
        worker.native_arena = arena
        worker.native_owners = owners
        worker.native_async_scheduling = True
        worker.native_capacity_enabled = False
        fenced = [0]

        def _fence():
            fenced[0] += 1
            done[0] = True

        worker._residency_fence = _fence

        old_floor = os.environ.get("KVCACHED_NATIVE_TORCH_FLOOR_BYTES")
        old_wait = os.environ.get("KVCACHED_NATIVE_ENSURE_WAIT_S")
        os.environ["KVCACHED_NATIVE_TORCH_FLOOR_BYTES"] = "0"
        os.environ["KVCACHED_NATIVE_ENSURE_WAIT_S"] = "2"
        try:
            initial_required = owners.required_pages()
            self.assertEqual(initial_required["s"], {0, 4})
            grown = worker._elastic_residency(
                initial_required, NS(hashes=None))
            self.assertEqual(grown, 4 << 20)
            self.assertEqual(fenced[0], 1)
            self.assertEqual(owners._executions, {})
            # First ensure saw {0, 4} and failed; after draining async-drop-11,
            # transition and retry saw only {4} and succeeded.
            self.assertEqual(ensure_calls, [frozenset({0, 4}), frozenset({4})])
            self.assertEqual(transition_calls, [frozenset({4})])
        finally:
            if old_floor is None:
                os.environ.pop("KVCACHED_NATIVE_TORCH_FLOOR_BYTES", None)
            else:
                os.environ["KVCACHED_NATIVE_TORCH_FLOOR_BYTES"] = old_floor
            if old_wait is None:
                os.environ.pop("KVCACHED_NATIVE_ENSURE_WAIT_S", None)
            else:
                os.environ["KVCACHED_NATIVE_ENSURE_WAIT_S"] = old_wait


if __name__ == "__main__":
    unittest.main()
