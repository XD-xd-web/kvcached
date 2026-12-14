# SPDX-License-Identifier: Apache-2.0
"""Mutation-driven sender compared with the independent full survey."""

from collections import defaultdict
import ast
import builtins
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wire = load('journal_test_wire', 'kvcached/integration/vllm/native_residency.py')
journal = load('journal_test_index', 'kvcached/integration/vllm/native_ownership_journal.py')
residency = load('journal_test_residency', 'kvcached/residency.py')


class Blocks(list):
    forbid_scan = False

    def __iter__(self):
        if self.forbid_scan:
            raise AssertionError('normal decode must not scan the pool')
        return super().__iter__()


class Pool:
    def __init__(self, n=64):
        self.blocks = Blocks(NS(block_id=i, is_null=i == 0, ref_cnt=0,
                                block_hash=None) for i in range(n))
        self.cached_block_hashes_by_block = {}
        self._reuse_watchers = {}

    def get_new_blocks(self, num_blocks):
        blocks = [b for b in self.blocks if not b.is_null and b.ref_cnt == 0][:num_blocks]
        if len(blocks) != num_blocks:
            raise ValueError('no free blocks')
        self._notify_reuse(blocks)
        for block in blocks:
            self._remove_cached_block_hashes(block)
            block.ref_cnt += 1
        return blocks

    def touch(self, blocks):
        for block in blocks:
            block.ref_cnt += 1

    def free_blocks(self, ordered_blocks):
        for block in ordered_blocks:
            block.ref_cnt -= 1

    def unpin_blocks(self, blocks, on_reuse):
        for block in blocks:
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse

    def _notify_reuse(self, blocks):
        for block in blocks:
            callback = self._reuse_watchers.pop(block.block_id, None)
            if callback is not None:
                callback(block)

    def _insert_block_hash(self, block_hash_with_group_id, block, num_tokens=None):
        if block.block_hash is None:
            block.block_hash = block_hash_with_group_id
        elif block.block_hash != block_hash_with_group_id:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id)

    def _remove_cached_block_hashes(self, block):
        keys = self.cached_block_hashes_by_block.pop(block.block_id, set())
        if block.block_hash is not None:
            keys.add(block.block_hash)
        block.block_hash = None
        return keys

    def reset_prefix_cache(self):
        if any(b.ref_cnt for b in self.blocks if not b.is_null):
            return False
        self.cached_block_hashes_by_block.clear()
        self._notify_reuse([self.blocks[bid] for bid in list(self._reuse_watchers)])
        for block in self.blocks:
            block.block_hash = None
        return True

    def evict_blocks(self, block_ids):
        for bid in block_ids:
            self._remove_cached_block_hashes(self.blocks[bid])


class JournalTests(unittest.TestCase):
    def make(self, *, verify=False):
        pool = Pool()
        managers = tuple(NS(block_pool=pool, req_to_blocks=defaultdict(list))
                         for _ in range(2))
        coordinator = NS(block_pool=pool, single_type_managers=managers)
        index = journal.NativeOwnershipJournal(coordinator)
        encoder = wire.NativeOwnershipEncoder(journal=index, verify=verify)
        output = NS(new_block_ids_to_zero=[], kv_cache_block_copies=[])
        native_layout = residency.Layout([residency.Storage('kv', 1024, 64)], [
            residency.BlockSpan('kv', group, group * 3, 16, 12, 64)
            for group in range(2)])
        self.owner = residency.ResidencyOwners(native_layout)
        return pool, managers, coordinator, index, encoder, output

    def check(self, coordinator, encoder, output, **kwargs):
        args = dict(epoch=encoder.epoch + 1, decode_group=lambda h: h[0], **kwargs)
        reference = wire.snapshot_ownership(coordinator, output, **args)
        frame = encoder.snapshot(coordinator, output, **args)
        if frame.version == 1:
            self.owner.replace(frame.owners)
        else:
            self.owner.apply_delta(frame.added, frame.removed)
        self.assertEqual(self.owner._owners,
                         {key: frozenset(value) for key, value in reference.owners.items()})
        pairs = [pair for value in reference.owners.values() for pair in value]
        self.assertEqual(self.owner.required_pages(), self.owner.layout.pages_for(pairs))
        self.assertEqual(frame.hashes, reference.hashes)
        return frame

    def test_unchanged_decode_skips_all_block_and_request_table_surveys(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        managers[0].req_to_blocks['r'].extend(pool.get_new_blocks(12))
        for block in pool.blocks[1:]:
            pool._insert_block_hash((0, str(block.block_id)), block)
        self.check(coordinator, encoder, output)
        pool.blocks.forbid_scan = True
        for manager in managers:
            manager.req_to_blocks.items = lambda: self.fail('request table scan')
            manager.req_to_blocks.values = lambda: self.fail('request table scan')
        for epoch in range(2, 12):
            frame = encoder.snapshot(coordinator, output, epoch=epoch, decode_group=lambda h: h[0])
            self.assertEqual((frame.version, frame.added, frame.removed), (2, {}, {}))
            self.assertEqual(encoder.stats['checked_blocks'], 0)
            self.assertEqual(encoder.stats['checked_requests'], 0)
            self.assertEqual(encoder.stats['full_scans'], 1)
        pool._insert_block_hash((1, 'late-alias'), pool.blocks[30])
        frame = encoder.snapshot(coordinator, output, epoch=12, decode_group=lambda h: h[0])
        self.assertEqual(frame.added, {'prefix': ((1, 30),)})
        self.assertEqual(encoder.stats['checked_blocks'], 1)

    def test_alias_dictionary_identity_and_hash_move_are_preserved(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        aliases = pool.cached_block_hashes_by_block
        self.check(coordinator, encoder, output)
        pool._insert_block_hash((0, 'a'), pool.blocks[2])
        pool._insert_block_hash((1, 'alias'), block=pool.blocks[2])
        self.check(coordinator, encoder, output)
        for key in pool._remove_cached_block_hashes(block=pool.blocks[2]):
            pool._insert_block_hash(key, pool.blocks[3])
        self.check(coordinator, encoder, output)
        self.assertIs(pool.cached_block_hashes_by_block, aliases)

    def test_copy_pins_watchers_reuse_and_host_skip_match_survey(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        source, dest = pool.get_new_blocks(2)
        managers[0].req_to_blocks['r'] = [source]
        pool._insert_block_hash((0, 'source'), source)
        self.check(coordinator, encoder, output)
        # Native CoW changes a request slot and takes an extra endpoint pin.
        managers[0].req_to_blocks['r'][0] = dest
        dest.ref_cnt += 1
        output.kv_cache_block_copies = [NS(src_block_id=source.block_id, dst_block_id=dest.block_id)]
        output.new_block_ids_to_zero = [dest.block_id]
        self.check(coordinator, encoder, output)
        reused = []
        pool.unpin_blocks(iter([source, dest]), lambda b: reused.append(b.block_id))
        output.kv_cache_block_copies = []; output.new_block_ids_to_zero = []
        self.check(coordinator, encoder, output,
                   skip_prefix={source.block_id}, hashes={dest.block_id: 'host', 63: 'unused'})
        pool._notify_reuse(blocks=iter([source]))
        self.assertEqual(reused, [source.block_id])
        self.check(coordinator, encoder, output)
        pool.free_blocks(reversed(managers[0].req_to_blocks.pop('r')))
        self.check(coordinator, encoder, output)

    def test_request_mutations_duplicates_nulls_and_rollbacks(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        table = managers[0].req_to_blocks; blocks = pool.get_new_blocks(6)
        table['r'] = [pool.blocks[0], blocks[0], blocks[0]]
        self.check(coordinator, encoder, output)
        methods = [lambda: table['r'].extend(blocks[1:3]),
                   lambda: table['r'].__setitem__(slice(1, 3), blocks[3:]),
                   lambda: table['r'].insert(1, blocks[0]),
                   lambda: table['r'].__delitem__(slice(1, 3)),
                   lambda: table['r'].__iadd__(blocks[:2]),
                   lambda: table['r'].__imul__(2),
                   lambda: table['r'].reverse(),
                   lambda: table['r'].sort(key=lambda b: b.block_id),
                   lambda: table['r'].pop(),
                   lambda: table['r'].remove(blocks[0]),
                   lambda: table.update(r=blocks[:1]),
                   lambda: table.__ior__({'s': blocks[1:2]}),
                   lambda: table.setdefault('t', []).append(blocks[2]),
                   lambda: table.popitem(),
                   lambda: table['r'].clear(),
                   lambda: table.clear()]
        for mutate in methods:
            mutate();self.check(coordinator, encoder, output)
        self.assertEqual(index.full_scans, 1)

    def test_partial_iterable_failure_is_observed_and_snapshot_failure_is_atomic(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        self.check(coordinator, encoder, output)
        block = pool.get_new_blocks(1)[0]
        def partial():
            yield block
            raise RuntimeError('iterator failure')
        with self.assertRaisesRegex(RuntimeError, 'iterator failure'):
            managers[0].req_to_blocks['r'].extend(partial())
        self.check(coordinator, encoder, output)
        pool._insert_block_hash((2, 'invalid-group'), block)
        before = {k: set(v) for k, v in index.owners.items()}
        old_epoch = encoder.epoch
        with self.assertRaises(ValueError):
            encoder.snapshot(coordinator, output, epoch=old_epoch + 1, decode_group=lambda h: h[0])
        self.assertEqual(index.owners, before)
        self.assertEqual(encoder.epoch, old_epoch)
        pool._remove_cached_block_hashes(block)
        self.check(coordinator, encoder, output)

    def test_cache_reset_checkpoints_and_failed_reset_does_not_rebuild(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        block = pool.get_new_blocks(1)[0];managers[0].req_to_blocks['r'] = [block]
        self.check(coordinator, encoder, output)
        self.assertFalse(pool.reset_prefix_cache())
        self.check(coordinator, encoder, output);self.assertEqual(index.full_scans, 1)
        pool.free_blocks(managers[0].req_to_blocks.pop('r'))
        pool._insert_block_hash((1, 'cached'), block)
        self.check(coordinator, encoder, output)
        self.assertTrue(pool.reset_prefix_cache())
        checkpoint = self.check(coordinator, encoder, output)
        self.assertEqual(checkpoint.version, 1)
        self.assertEqual(index.full_scans, 2)

    def test_unsupported_state_and_hook_replacement_fail_before_delivery(self):
        pool, managers, coordinator, index, encoder, output = self.make()
        self.check(coordinator, encoder, output)
        hook = pool.touch;pool.touch = lambda blocks: None
        with self.assertRaisesRegex(ValueError, 'metadata or hooks changed'):
            encoder.snapshot(coordinator, output, epoch=2, decode_group=lambda h: h[0])
        self.assertEqual(encoder.epoch, 1)
        pool.touch = hook
        managers[0].req_to_blocks = {}
        with self.assertRaisesRegex(ValueError, 'metadata or hooks changed'):
            encoder.snapshot(coordinator, output, epoch=2, decode_group=lambda h: h[0])
        pool = Pool();managers = [NS(block_pool=pool, req_to_blocks={'active': []})]
        with self.assertRaises(ValueError):
            journal.NativeOwnershipJournal(NS(block_pool=pool, single_type_managers=managers))

    def test_verification_detects_bypassed_mutation_before_committing(self):
        pool, managers, coordinator, index, encoder, output = self.make(verify=True)
        self.check(coordinator, encoder, output)
        pool.blocks[31].ref_cnt = 1  # deliberately bypass every supported API
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            encoder.snapshot(coordinator, output, epoch=2, decode_group=lambda h: h[0])
        self.assertEqual(encoder.epoch, 1)
        self.assertFalse(index.owners['native-pins'])
        pool.touch([pool.blocks[31]])
        self.check(coordinator, encoder, output)

    def test_scheduler_installs_journal_after_locality_and_preserves_reset_and_eviction(self):
        locality = load('journal_combo_locality', 'kvcached/native_locality.py')
        helpers = load('journal_combo_gate', 'tests/test_native_gate.py')
        pool = Pool()
        pool.num_gpu_blocks = 64
        queue = helpers._LinkedQueue(pool.blocks[1:])
        pool.free_block_queue = queue
        pool.get_num_free_blocks = lambda: queue.num_free_blocks

        def allocate(n):
            blocks = queue.popleft_n(n)
            pool._notify_reuse(blocks)
            for block in blocks:
                pool._remove_cached_block_hashes(block)
                block.ref_cnt += 1
            return blocks

        def release(ordered_blocks):
            freed = []
            for block in ordered_blocks:
                block.ref_cnt -= 1
                if not block.ref_cnt and not block.is_null:freed.append(block)
            queue.append_n(freed)

        pool.get_new_blocks = allocate
        pool.free_blocks = release
        managers = tuple(NS(block_pool=pool, req_to_blocks=defaultdict(list))
                         for _ in range(2))
        coordinator = NS(block_pool=pool, single_type_managers=managers)
        native_layout = residency.Layout([residency.Storage('kv', 1024, 64)], [
            residency.BlockSpan('kv', group, 0, 16, 12, 64) for group in range(2)])
        self.owner = residency.ResidencyOwners(native_layout)

        class Base:
            def __init__(self):
                self.vllm_config = NS(scheduler_config=NS(async_scheduling=False),
                    parallel_config=NS(world_size=1, data_parallel_size=1))
                self.kv_cache_manager = NS(coordinator=coordinator)
                self.cache_config = NS(kv_cache_memory_bytes=1024)
                self.max_num_running_reqs = 64

        modules = {
            'kvcached.integration.vllm.native_executor': NS(executor_for=lambda cfg: None),
            'kvcached.native_locality': locality,
            'kvcached.residency': residency}
        original_import = builtins.__import__

        def isolated_import(name, *args, **kwargs):
            return modules[name] if name in modules else original_import(name, *args, **kwargs)

        namespace = dict(Scheduler=Base, os=os, json=json, math=math, time=time,
            NativeOwnershipJournal=journal.NativeOwnershipJournal,
            NativeOwnershipEncoder=wire.NativeOwnershipEncoder,
            native_value=NS(enabled=lambda: False),
            native_gate=NS(layout_description=lambda: dict(
                version=1, rank=0, **native_layout.describe())))
        namespace['__builtins__'] = dict(vars(builtins), __import__=isolated_import)
        tree = ast.parse((ROOT/'kvcached/integration/vllm/native_scheduler.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                    and n.name == 'NativeResidencyScheduler')
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'combo_scheduler', 'exec'), namespace)
        env = {'KVCACHED_NATIVE_PAGE_LOCALITY':'1', 'KVCACHED_NATIVE_PAGE_DENSITY':'1',
               'KVCACHED_NATIVE_GATE':'1', 'KVCACHED_NATIVE_CAPACITY':'0',
               'KVCACHED_NATIVE_OWNERSHIP_DIFF':'1', 'KVCACHED_NATIVE_OWNERSHIP_JOURNAL':'1',
               'KVCACHED_NATIVE_OWNERSHIP_VERIFY':'1', 'KVCACHED_NATIVE_DYNAMIC_SEQS':'0',
               'KVCACHED_NATIVE_RESTORE_GATE':'0', 'KVCACHED_NATIVE_ACTIVE_ZONE_RATIO':'0.5'}
        with patch.dict(os.environ, env):scheduler = namespace['NativeResidencyScheduler']()
        encoder = scheduler._ownership_encoder
        self.assertIs(pool.reset_prefix_cache, encoder.journal.hooks['reset_prefix_cache'])
        self.assertIsNot(pool.reset_prefix_cache.__wrapped__, Pool.reset_prefix_cache)
        output = NS(new_block_ids_to_zero=[], kv_cache_block_copies=[])
        self.check(coordinator, encoder, output)
        blocks = pool.get_new_blocks(2)
        managers[0].req_to_blocks['r'].extend(blocks)
        pool._insert_block_hash((0, 'primary'), blocks[0])
        pool._insert_block_hash((1, 'alias'), blocks[0])
        self.check(coordinator, encoder, output)
        pool.free_blocks(managers[0].req_to_blocks.pop('r'))
        self.check(coordinator, encoder, output)
        pool.evict_blocks({blocks[0].block_id})
        self.check(coordinator, encoder, output)
        self.assertTrue(pool.reset_prefix_cache())
        self.assertEqual(self.check(coordinator, encoder, output).version, 1)
        self.assertEqual(encoder.journal.full_scans, 2)
        self.assertEqual(set(scheduler._page_locality.ages), set(range(1, 64)))

    def test_randomized_native_lifecycles_and_shared_pages(self):
        pool, managers, coordinator, index, encoder, output = self.make(verify=True)
        rng = random.Random(921)
        self.check(coordinator, encoder, output)
        for step in range(400):
            table = rng.choice(managers).req_to_blocks
            rid = str(rng.randrange(5));blocks = table.get(rid, [])
            action = rng.randrange(6)
            if action == 0 and sum(b.ref_cnt == 0 and not b.is_null for b in pool.blocks):
                table[rid].extend(pool.get_new_blocks(1))
            elif action == 1 and blocks:
                block = rng.choice(blocks);pool.touch([block]);table[rid].append(block)
            elif action == 2 and blocks:
                pool.free_blocks(reversed(table.pop(rid)))
            elif action == 3:
                bid = rng.randrange(1, 64)
                pool._insert_block_hash((rng.randrange(2), str(step)), pool.blocks[bid])
            elif action == 4:
                pool._remove_cached_block_hashes(pool.blocks[rng.randrange(1, 64)])
            elif action == 5:
                pool.reset_prefix_cache()
            output.new_block_ids_to_zero = [rng.randrange(64)] if step % 11 == 0 else []
            self.check(coordinator, encoder, output)


if __name__ == '__main__':
    unittest.main()
