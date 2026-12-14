# SPDX-License-Identifier: Apache-2.0
"""Wire epochs and incremental owners against authoritative replacement."""

import ast
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import pickle
import random
import sys
import time
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wire = load('delta_wire_test', 'kvcached/integration/vllm/native_residency.py')
core = load('delta_residency_test', 'kvcached/residency.py')


def layout():
    return core.Layout([core.Storage('kv', 96, 16), core.Storage('state', 48, 16)], [
        core.BlockSpan('kv', 0, 0, 12, 12, 8),
        core.BlockSpan('kv', 1, 3, 12, 9, 8),
        core.BlockSpan('state', 1, 0, 6, 6, 8)])


def fixture():
    blocks = [NS(block_id=i, ref_cnt=0, block_hash=None, is_null=i == 0)
              for i in range(8)]
    pool = NS(blocks=blocks, cached_block_hashes_by_block={}, _reuse_watchers={})
    managers = [NS(block_pool=pool, req_to_blocks={}) for _ in range(2)]
    return (NS(block_pool=pool, single_type_managers=managers),
            NS(new_block_ids_to_zero=[], kv_cache_block_copies=[]))


class EncoderTests(unittest.TestCase):
    def test_major_cache_reset_sends_a_consecutive_full_checkpoint(self):
        coordinator, output = fixture()
        pool = coordinator.block_pool
        for block in pool.blocks[1:]:
            block.block_hash = (0, str(block.block_id))
        encoder = wire.NativeOwnershipEncoder()
        encoder.snapshot(coordinator, output, epoch=1, decode_group=lambda x: x[0])
        for block in pool.blocks[1:]:
            block.block_hash = None
        checkpoint = encoder.snapshot(coordinator, output, epoch=2,
                                      decode_group=lambda x: x[0])
        self.assertEqual((checkpoint.version, checkpoint.epoch), (1, 2))
        self.assertFalse(checkpoint.owners['prefix'])
        self.assertEqual(encoder.snapshot(coordinator, output, epoch=3,
                                         decode_group=lambda x: x[0]).base_epoch, 2)

    def test_baseline_then_empty_diff_pickle_roundtrip(self):
        coordinator, output = fixture()
        encoder = wire.NativeOwnershipEncoder()
        first = encoder.snapshot(coordinator, output, epoch=1, decode_group=lambda x: x[0])
        second = encoder.snapshot(coordinator, output, epoch=2, decode_group=lambda x: x[0])
        self.assertEqual(first.version, 1)
        self.assertEqual((second.version, second.base_epoch, second.epoch), (2, 1, 2))
        self.assertFalse(second.added or second.removed)
        self.assertEqual(pickle.loads(pickle.dumps(second)), second)

    def test_dynamic_aliases_pins_watchers_and_copy_match_full_snapshot(self):
        coordinator, output = fixture()
        encoder, owners = wire.NativeOwnershipEncoder(), core.ResidencyOwners(layout())
        for epoch in range(1, 5):
            pool = coordinator.block_pool
            if epoch == 2:
                pool.blocks[2].block_hash = (0, 'primary')
                pool.cached_block_hashes_by_block[2] = {(1, 'new-alias')}
                pool.blocks[3].ref_cnt = 1
                pool._reuse_watchers[4] = object()
            elif epoch == 3:
                coordinator.single_type_managers[1].req_to_blocks['r'] = [pool.blocks[2]]
                output.kv_cache_block_copies = [NS(src_block_id=5, dst_block_id=6)]
            elif epoch == 4:
                pool.cached_block_hashes_by_block[2].clear()
                pool.blocks[2].block_hash = None
                pool.blocks[3].ref_cnt = 0
                pool._reuse_watchers.clear()
                output.kv_cache_block_copies = []
            kwargs = dict(epoch=epoch, decode_group=lambda x: x[0],
                          hashes={2: 'host', 7: 'not-requested'})
            frame = encoder.snapshot(coordinator, output, **kwargs)
            reference = wire.snapshot_ownership(coordinator, output, **kwargs)
            if frame.version == 1:
                owners.replace(frame.owners)
            else:
                owners.apply_delta(frame.added, frame.removed)
            self.assertEqual(owners._owners,
                             {key: frozenset(value) for key, value in reference.owners.items()})
            self.assertEqual(frame.hashes, reference.hashes)

    def test_bad_epoch_or_layout_does_not_advance_sender_baseline(self):
        coordinator, output = fixture()
        encoder = wire.NativeOwnershipEncoder()
        kwargs = dict(decode_group=lambda x: x[0])
        encoder.snapshot(coordinator, output, epoch=1, **kwargs)
        for epoch in (1, 3, True):
            with self.assertRaises(ValueError):
                encoder.snapshot(coordinator, output, epoch=epoch, **kwargs)
            self.assertEqual(encoder.epoch, 1)
        coordinator.block_pool.blocks.append(NS(
            block_id=8, ref_cnt=0, block_hash=None, is_null=False))
        with self.assertRaises(ValueError):
            encoder.snapshot(coordinator, output, epoch=2, **kwargs)
        self.assertEqual(encoder.epoch, 1)
        coordinator.block_pool.blocks.pop()
        self.assertEqual(encoder.snapshot(coordinator, output, epoch=2, **kwargs).base_epoch, 1)


class IncrementalOwnersTests(unittest.TestCase):
    def test_shared_page_and_multiple_owners_survive_partial_release(self):
        owners = core.ResidencyOwners(layout())
        owners.replace({'requests': [(0, 0)], 'prefix': [(0, 0), (1, 0)]})
        before = owners.required_pages()
        owners.apply_delta({}, {'requests': [(0, 0)]})
        self.assertEqual(owners.required_pages(), before)
        owners.apply_delta({}, {'prefix': [(0, 0)]})
        self.assertEqual(owners.required_pages(), before)
        owners.apply_delta({}, {'prefix': [(1, 0)]})
        self.assertFalse(any(owners.required_pages().values()))

    def test_invalid_multi_owner_update_is_atomic(self):
        owners = core.ResidencyOwners(layout())
        owners.replace({'requests': [(0, 0)]})
        before = owners.snapshot()
        for added, removed in [({'prefix': [(1, 2)]}, {'requests': [(0, 7)]}),
                               ({'prefix': [(1, 8)]}, {'requests': [(0, 0)]}),
                               ({'requests': [(0, 0)]}, {}),
                               ({'prefix': [(0, 1)]}, {'prefix': [(0, 1)]})]:
            with self.assertRaises(ValueError):
                owners.apply_delta(added, removed)
            self.assertEqual(owners.snapshot(), before)

    def test_noop_and_owner_transfer_do_not_reproject_pages(self):
        owners = core.ResidencyOwners(layout())
        owners.replace({'requests': [(0, 0)]})
        owners.apply_delta({'prefix': [(0, 1)]}, {})
        before = owners.required_pages()
        def forbidden(_pairs):
            raise AssertionError('unchanged live blocks must not be reprojected')
        owners.layout.pages_for = forbidden
        owners.apply_delta({}, {})
        owners.apply_delta({'prefix': [(0, 0)]}, {'requests': [(0, 0)]})
        self.assertEqual(owners.required_pages(), before)
        self.assertEqual(owners.incremental_rebuilds, 1)

    def test_legacy_and_execution_changes_rebuild_before_next_delta(self):
        owners = core.ResidencyOwners(layout())
        owners.replace({'requests': [(0, 0)]})
        owners.apply_delta({'prefix': [(0, 1)]}, {})
        done = [False]
        owners.begin_execution('copy', [(1, 7)], lambda: done[0])
        owners.replace({'requests': []})
        owners.apply_delta({}, {'prefix': [(0, 1)]})
        self.assertEqual(owners.required_pages(), owners.layout.pages_for([(1, 7)]))
        done[0] = True
        owners.collect_completed()
        owners.apply_delta({'requests': [(0, 0)]}, {})
        self.assertEqual(owners.required_pages(), owners.layout.pages_for([(0, 0)]))
        # Only the two legacy replace() calls trigger full rebuilds;
        # begin_execution() and collect_completed() update refcounts incrementally.
        self.assertEqual(owners.incremental_rebuilds, 2)

    def test_randomized_differential_with_shared_pages_and_executions(self):
        rng = random.Random(117)
        incremental, reference = (core.ResidencyOwners(layout()) for _ in range(2))
        state = {key: set() for key in ('requests', 'prefix', 'step-io', 'native-pins')}
        incremental.replace(state)
        reference.replace(state)
        pending = []
        for i in range(500):
            key = rng.choice(list(state))
            pair = (rng.randrange(2), rng.randrange(8))
            if pair in state[key]:
                state[key].remove(pair)
                incremental.apply_delta({}, {key: [pair]})
            else:
                state[key].add(pair)
                incremental.apply_delta({key: [pair]}, {})
            reference.replace({key: state[key]})
            if i % 17 == 0:
                done = [False]
                for owner in (incremental, reference):
                    owner.begin_execution(str(i), [pair], lambda done=done: done[0])
                pending.append(done)
            if i % 13 == 0 and pending:
                pending.pop(0)[0] = True
                self.assertEqual(incremental.collect_completed(), reference.collect_completed())
            self.assertEqual(incremental._owners, reference._owners)
            self.assertEqual(incremental.required_pages(), reference.required_pages())


class BaseWorker:
    def execute_model(self, output):
        self.forwards += 1
        return output


worker_source = ROOT / 'kvcached/integration/vllm/ascend_generic_worker.py'
tree = ast.parse(worker_source.read_text(encoding='utf-8'))
method = next(node for node in ast.walk(tree)
              if isinstance(node, ast.FunctionDef) and node.name == '_execute_with_residency')
wrapper = ast.ClassDef(name='TestWorker', bases=[ast.Name(id='BaseWorker', ctx=ast.Load())],
                       keywords=[], body=[method], decorator_list=[])
scope = dict(BaseWorker=BaseWorker, native_gate=NS(installed=lambda: False), os=os, time=time)
exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
             str(worker_source), 'exec'), scope)


class WorkerDeliveryTests(unittest.TestCase):
    def worker(self):
        worker = scope['TestWorker']()
        worker.native_owners = core.ResidencyOwners(layout())
        worker.native_arena = NS(residency=NS(poisoned=False), ensure=lambda pages: None)
        worker.native_epoch = worker.native_steps = worker.forwards = 0
        worker.native_mapped_revision = -1
        worker.native_capacity_enabled = worker.native_elastic = False
        worker._trace_residency = lambda *args, **kwargs: None
        return worker

    def baseline(self, worker):
        frame = wire.NativeOwnership(1, 1, 8, 2, {'requests': ((0, 0),)})
        worker._execute_with_residency(NS(total_num_scheduled_tokens=1, kvcached_ownership=frame))
        return frame

    def test_wire_delta_clears_worker_dummy_owners(self):
        worker = self.worker()
        self.baseline(worker)
        worker.native_owners.replace({'runtime-dummy': [(1, 7)]})
        frame = wire.NativeOwnershipDelta(2, 2, 1, 8, 2, {'prefix': ((0, 1),)}, {})
        worker._execute_with_residency(NS(total_num_scheduled_tokens=1, kvcached_ownership=frame))
        self.assertEqual(worker.native_owners._owners['runtime-dummy'], frozenset())
        self.assertEqual(worker.native_epoch, 2)
        self.assertEqual(worker.forwards, 2)

    def test_delta_cannot_replace_initial_full_baseline(self):
        worker = self.worker()
        frame = wire.NativeOwnershipDelta(2, 1, 0, 8, 2,
                                         {'requests': ((0, 0),)}, {})
        before = worker.native_owners.snapshot()
        with self.assertRaises(ValueError):
            worker._execute_with_residency(NS(total_num_scheduled_tokens=1,
                                               kvcached_ownership=frame))
        self.assertEqual(worker.native_owners.snapshot(), before)
        self.assertEqual(worker.forwards, 0)

    def test_lost_duplicate_or_wrong_base_delta_fails_before_state_changes(self):
        worker = self.worker()
        self.baseline(worker)
        frame = wire.NativeOwnershipDelta(2, 2, 1, 8, 2, {'prefix': ((0, 1),)}, {})
        before = worker.native_owners.snapshot()
        for bad in [replace(frame, epoch=3), replace(frame, base_epoch=0),
                    replace(frame, base_epoch=True), replace(frame, num_blocks=7),
                    replace(frame, version=3), replace(frame, added={'runtime-dummy': ((0, 1),)})]:
            with self.assertRaises(ValueError):
                worker._execute_with_residency(NS(total_num_scheduled_tokens=1, kvcached_ownership=bad))
            self.assertEqual(worker.native_owners.snapshot(), before)
            self.assertEqual(worker.forwards, 1)
        worker._execute_with_residency(NS(total_num_scheduled_tokens=1, kvcached_ownership=frame))
        with self.assertRaises(ValueError):
            worker._execute_with_residency(NS(total_num_scheduled_tokens=1, kvcached_ownership=frame))
        self.assertEqual(worker.forwards, 2)

    def test_poisoned_arena_fails_even_when_ownership_is_unchanged(self):
        worker = self.worker()
        first = self.baseline(worker)
        worker.native_arena.residency.poisoned = True
        with self.assertRaisesRegex(RuntimeError, 'poisoned'):
            worker._execute_with_residency(NS(total_num_scheduled_tokens=1,
                kvcached_ownership=replace(first, epoch=2)))
        self.assertEqual(worker.forwards, 1)

    def test_host_restore_hashes_are_not_skipped_on_an_empty_delta(self):
        worker = self.worker()
        self.baseline(worker)
        calls = []
        worker.native_elastic = True
        worker._elastic_residency = lambda pages, frame: calls.append(frame.hashes)
        frame = wire.NativeOwnershipDelta(2, 2, 1, 8, 2, {}, {}, {0: 'restore'})
        worker._execute_with_residency(NS(total_num_scheduled_tokens=1, kvcached_ownership=frame))
        self.assertEqual(calls, [{0: 'restore'}])


if __name__ == '__main__':
    unittest.main()
