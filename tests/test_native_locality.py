# SPDX-License-Identifier: Apache-2.0
"""Physical placement hints must preserve the native free-block contract."""
import ast
from collections import Counter
import importlib.util
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


r = load('locality_residency_test', 'kvcached/residency.py')
m = load('native_locality_test', 'kvcached/native_locality.py')
gate_tests = load('locality_gate_tests', 'tests/test_native_gate.py')


def layout(n=24, page=8):
    # Two non-contiguous layer regions, with an intentionally misaligned second.
    return r.Layout([r.Storage('s', 4*n+3, page)], [
        r.BlockSpan('s', group, offset, 2, 2, n)
        for group in (0, 1) for offset in (0, 2*n+3)])


def pool_for(geometry, queue_type=None):
    blocks = [NS(block_id=i, is_null=i == 0, ref_cnt=int(i == 0),
                 block_hash=None, prev_free_block=None, next_free_block=None)
              for i in range(geometry.num_blocks)]
    pool = NS(blocks=blocks, _reuse_watchers={}, cached_block_hashes_by_block={})
    queue_type = queue_type or gate_tests._LinkedQueue
    pool.free_block_queue = queue_type(blocks[1:])
    def evict(ids):
        for i in ids:
            blocks[i].block_hash = None
            pool.cached_block_hashes_by_block.pop(i, None)
    pool.evict_blocks = evict
    def reset():
        evict(range(len(blocks)))
        return True
    pool.reset_prefix_cache = reset
    return pool


class LocalityTests(unittest.TestCase):
    def make(self, n=24, page=8, queue_type=None):
        geometry = m.PageGeometry([layout(n, page), layout(n, page)])
        pool = pool_for(geometry, queue_type)
        return pool, m.PageLocalityAllocator(pool, geometry, n//2).install()

    def assert_index(self, pool, allocator):
        queue = pool.free_block_queue
        ids = []
        node = queue.fake_free_list_head.next_free_block
        while node is not queue.fake_free_list_tail:
            ids.append(node.block_id)
            node = node.next_free_block
        self.assertEqual(len(ids), queue.num_free_blocks)
        self.assertEqual(set(ids), set(allocator.ages))
        protected = (set(range(len(pool.blocks))) - set(ids)) | set(pool._reuse_watchers)
        expected = Counter(p for bid in protected for p in allocator.geometry.block_pages[bid])
        self.assertEqual(+expected, +allocator.active)
        self.assertEqual(allocator.protected_count, len(protected))
        self.assertEqual(allocator.active_bytes,
                         sum(allocator.geometry.weights[p] for p in expected if expected[p]))
        self.assertEqual(allocator.costs, {
            bid: sum(allocator.geometry.weights[p] for p in allocator.geometry.block_pages[bid]
                     if not expected[p]) for bid in ids})
        if allocator.dense_mode:
            self.assertEqual(allocator.densities, {
                bid: sum(expected[p] for p in allocator.geometry.block_pages[bid])
                for bid in ids})

    def test_geometry_roundtrip_and_rank_disagreement(self):
        original = layout()
        wire = original.describe()
        clone = r.Layout([r.Storage(**s) for s in wire['storages']],
                         [r.BlockSpan(**s) for s in wire['spans']])
        self.assertEqual(m.PageGeometry([original, clone]).num_blocks, 24)
        with self.assertRaisesRegex(ValueError, 'TP ranks'):
            m.PageGeometry([original, layout(page=16)])

    def test_rejects_non_equivalent_cache_groups(self):
        bad = r.Layout([r.Storage('s', 48, 8)], [
            r.BlockSpan('s', 0, 0, 1, 1, 24),
            r.BlockSpan('s', 1, 24, 1, 1, 24)])
        with self.assertRaisesRegex(ValueError, 'identical'):
            m.PageGeometry([bad])

    def test_minimum_physical_growth_and_live_aliases(self):
        pool, a = self.make()
        # Aliases are added after installation, including on the cheapest block.
        cheapest = min(a.ages, key=lambda b: a._entry(b))
        pool.cached_block_hashes_by_block[cheapest] = {'new-alias'}
        oracle = min(a.ages, key=lambda b: a._entry(b))
        chosen = pool.free_block_queue.popleft_n(1)[0]
        self.assertEqual(chosen.block_id, oracle)
        self.assert_index(pool, a)
        # Each choice updates the next block's true incremental page cost.
        for _ in range(8):
            oracle = min(a.ages, key=lambda b: a._entry(b))
            self.assertEqual(pool.free_block_queue.popleft_n(1)[0].block_id, oracle)
        self.assert_index(pool, a)

    def test_bulk_free_prepend_remove_and_reset(self):
        pool, a = self.make()
        q = pool.free_block_queue
        allocated = q.popleft_n(9)
        q.append_n(allocated[:4])
        q.prepend_n(allocated[4:])
        q.remove(pool.blocks[11])
        pool.blocks[12].block_hash = 'old'
        pool.evict_blocks([12])
        pool.reset_prefix_cache()
        self.assert_index(pool, a)
        self.assertLess(a.ages[allocated[4].block_id], a.ages[allocated[8].block_id])

    def test_uncached_capacity_is_used_before_overwriting_a_cached_prefix(self):
        pool, a = self.make()
        nearest = min(a.ages, key=lambda b: a.costs[b])
        pool.cached_block_hashes_by_block[nearest] = {'recent-prefix'}
        chosen = pool.free_block_queue.popleft_n(1)[0]
        self.assertNotEqual(chosen.block_id, nearest)

    def test_demand_failure_is_atomic(self):
        pool, a = self.make()
        before = dict(a.ages)
        for n in (-1, 24, True):
            with self.assertRaises(ValueError):
                pool.free_block_queue.popleft_n(n)
            self.assertEqual(a.ages, before)
        self.assert_index(pool, a)

    def test_watcher_lifetime_across_allocation_and_free(self):
        pool, a = self.make()
        q = pool.free_block_queue
        pool._reuse_watchers[9] = object()
        q.popleft_n(0)
        self.assert_index(pool, a)
        q.remove(pool.blocks[9])
        del pool._reuse_watchers[9]
        q.append(pool.blocks[9])
        q.popleft_n(0)
        self.assert_index(pool, a)

    def test_random_mutations_match_bruteforce_greedy(self):
        pool, a = self.make(96)
        q = pool.free_block_queue
        rng = random.Random(173)
        allocated = {}
        for _ in range(1200):
            if allocated and (not a.ages or rng.random() < .47):
                ids = rng.sample(list(allocated), min(len(allocated), rng.randrange(1, 6)))
                blocks = [allocated.pop(i) for i in ids]
                (q.append_n if rng.random() < .5 else q.prepend_n)(blocks)
            elif a.ages:
                bid = rng.choice(list(a.ages))
                if rng.random() < .3:
                    pool.cached_block_hashes_by_block[bid] = {'alias'}
                expected = min(a.ages, key=lambda b: a._entry(b))
                block = q.popleft_n(1)[0]
                self.assertEqual(block.block_id, expected)
                allocated[block.block_id] = block
            self.assert_index(pool, a)
        self.assertLessEqual(len(a.heap), max(64, 4*len(a.ages)))

    def test_cold_selection_frees_complete_physical_pages(self):
        pool, a = self.make()
        for block in pool.blocks[1:]:
            block.block_hash = 'cached'
        pool._reuse_watchers[10] = object()
        chosen = a.select_cold(range(1, 24), 6)
        self.assertTrue(chosen)
        self.assertLessEqual(len(chosen), 6)
        self.assertNotIn(10, chosen)
        remaining = set(range(24)) - set(chosen)
        pages_before = set(p for b in range(24) for p in a.geometry.block_pages[b])
        pages_after = set(p for b in remaining for p in a.geometry.block_pages[b])
        self.assertTrue(pages_before - pages_after)
        self.assert_index(pool, a)

    def test_native_queue_contract(self):
        source_root = os.getenv('KVCACHED_VLLM_SOURCE')
        if not source_root:
            self.skipTest('Set KVCACHED_VLLM_SOURCE to validate the installed native queue')
        source = Path(source_root) / 'vllm/v1/core/kv_cache_utils.py'
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == 'FreeKVCacheBlockQueue']
        self.assertEqual(len(nodes), 1)
        # Native queue only needs KVCacheBlock construction for its sentinels.
        def block_type(block_id, **kwargs):
            return NS(block_id=block_id, is_null=False, ref_cnt=0,
                      block_hash=None, prev_free_block=None, next_free_block=None, **kwargs)
        import __future__
        namespace = {'KVCacheBlock': block_type}
        code = compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec',
                       flags=__future__.annotations.compiler_flag)
        exec(code, namespace)
        pool, a = self.make(queue_type=namespace['FreeKVCacheBlockQueue'])
        q = pool.free_block_queue
        blocks = q.popleft_n(11)
        q.append_n(blocks[:5]);q.prepend_n(blocks[5:])
        q.remove(pool.blocks[8]);q.append(pool.blocks[8])
        self.assert_index(pool, a)

    def test_scheduler_uses_geometry_and_keeps_bounded_fallback(self):
        pool, a = self.make()
        pool.blocks[23].block_hash = 'isolated'
        sched = object.__new__(gate_tests.Scheduler)
        sched.kv_cache_manager = NS(coordinator=NS(block_pool=pool))
        sched._prefix_value = None
        sched._page_locality = a
        # No complete page fits: the scheduler must still make bounded progress.
        self.assertEqual([b.block_id for b in sched._select_cold_nodes(limit=1)], [23])
        self.assertEqual(sched._select_cold_nodes(limit=0), [])
        for block in pool.blocks[1:]:
            block.block_hash = 'cached'
        chosen = sched._select_cold_nodes(limit=6)
        self.assertGreater(len(chosen), 0)
        self.assertLessEqual(len(chosen), 6)

    def test_density_prefers_fuller_pages_even_when_their_free_slots_are_newer(self):
        native_layout = r.Layout([r.Storage('s', 256, 16)], [
            r.BlockSpan('s', group, 0, 1, 1, 256) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout]);pool = pool_for(geometry)
        q = pool.free_block_queue
        for bid in [1, 2] + list(range(16, 256, 16)):q.remove(pool.blocks[bid])
        for bid in range(3, 16):q.remove(pool.blocks[bid]);q.append(pool.blocks[bid])
        a = m.PageLocalityAllocator(pool, geometry, density=True).install()
        self.assertEqual(q.popleft_n(2), [pool.blocks[3], pool.blocks[4]])
        self.assertTrue(a.dense_mode)
        self.assert_index(pool, a)

    def fragmented(self, enabled):
        geometry = m.PageGeometry([layout(256, 32)])
        pool = pool_for(geometry);rng = random.Random(611)
        live = [pool.blocks[i] for i in rng.sample(range(1, 256), 64)]
        for block in pool.blocks[1:]:block.block_hash = 'cached'
        for block in live:pool.free_block_queue.remove(block)
        a = m.PageLocalityAllocator(pool, geometry, 128, density=enabled).install()
        pool.free_block_queue.popleft_n(0)
        return pool, a, live

    def test_density_optin_and_small_dense_pool_keep_original_policy(self):
        pool, a, _ = self.fragmented(False)
        self.assertFalse(a.dense_mode)
        pool, a = self.make(256, 32)
        a.density_enabled = True
        q = pool.free_block_queue;live = q.popleft_n(64)
        for _ in range(50):
            new = q.popleft_n(4);q.append_n(live[:4]);live = live[4:] + new
            self.assertFalse(a.dense_mode)
        self.assert_index(pool, a)

    def test_density_mode_clears_after_fragmentation_is_released(self):
        pool, a, live = self.fragmented(True)
        self.assertTrue(a.dense_mode)
        pool.free_block_queue.append_n(live)
        pool.free_block_queue.popleft_n(0)
        self.assertFalse(a.dense_mode)
        self.assertEqual(a.densities, {})
        self.assertEqual(a.mode_switches, 2)
        self.assert_index(pool, a)

    def test_density_random_mutations_match_full_page_reference_counts(self):
        pool, a, live = self.fragmented(True)
        self.assertTrue(a.dense_mode)
        q = pool.free_block_queue;rng = random.Random(1003)
        for step in range(500):
            if step % 17 == 0:
                bid = rng.choice(list(a.ages));pool._reuse_watchers[bid] = object()
            if step % 23 == 0:pool._reuse_watchers.clear()
            q.popleft_n(0)
            expected = min(a.ages, key=a._entry)
            block = q.popleft_n(1)[0]
            self.assertEqual(block.block_id, expected)
            index = rng.randrange(len(live));retired = live[index];live[index] = block
            retired.block_hash = 'new-cache'
            (q.append_n if step % 2 else q.prepend_n)([retired])
            self.assert_index(pool, a)

    def test_owner_summary_is_read_only_and_reports_transient_owners(self):
        source = ROOT / 'kvcached/integration/vllm/ascend_generic_worker.py'
        tree = ast.parse(source.read_text());node = next(
            x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef)
            and x.name == 'kvcached_native_ownership_summary')
        ns = {};exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), ns)
        owners = r.ResidencyOwners(layout());owners.replace({
            'requests': [(0, 3)], 'prefix': [(0, 4), (1, 6)],
            'step-io': [(0, 12)], 'null': [(0, 0)]})
        before = owners.snapshot();worker = NS(native_owners=owners, native_epoch=7, rank=0)
        result = ns[node.name](worker)
        self.assertEqual(owners.snapshot(), before)
        self.assertEqual(result['epoch'], 7)
        self.assertEqual(result['kinds']['prefix'], dict(block_pairs=2, physical_bytes=None))
        self.assertGreater(result['kinds']['step-io']['physical_bytes'], 0)
        active = owners.required_pages_excluding(owners._owners['prefix'])
        expected = sum(len(pages) * owners.layout.storages[k].page_bytes for k, pages in active.items())
        self.assertEqual(result['active_physical_bytes'], expected)

    def test_reuse_mapped_mode_orders_four_tiers_handles_lazy_hashes_and_toggles(self):
        native_layout = r.Layout([r.Storage('s', 16, 4)], [
            r.BlockSpan('s', group, 0, 1, 1, 16) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        q = pool.free_block_queue
        # Page 0 [0..3]: block 0 is null/active -> costs[1..3] == 0.
        # Page 1 [4..7], Page 2 [8..11], Page 3 [12..15]: all unactive -> cost == 4.
        pool.blocks[2].block_hash = 'cached-active'
        pool.blocks[4].block_hash = 'cached-cold'
        pool.blocks[8].block_hash = 'cached-cold-2'
        pool.blocks[12].block_hash = 'cached-cold-3'
        a = m.PageLocalityAllocator(pool, geometry).install()

        self.assertFalse(a.reuse_mapped)
        self.assertFalse(a.set_reuse_mapped(False))
        self.assertTrue(a.set_reuse_mapped(True))
        self.assertEqual(a.reuse_mapped_switches, 1)

        # Tier 0: cost=0 uncached (1, 3), Tier 1: cached in LRU order (2, 4, 8, 12),
        # Tier 2: cost>0 uncached (5..).
        got_first_three = [b.block_id for b in q.popleft_n(3)]
        self.assertEqual(got_first_three, [1, 3, 2])

        # Lazy hash drop on block 4 (without evict_blocks) must invalidate stale tier 1
        # so 8 is chosen first; picking 8 activates page 2 [8..11] (9..11 become tier 0),
        # and then cached block 12 (tier 1) still beats demoted block 4 (tier 2).
        pool.blocks[4].block_hash = None
        got_next = [b.block_id for b in q.popleft_n(5)]
        self.assertEqual(got_next, [8, 9, 10, 11, 12])
        # Picking 12 activates page 3 [12..15], turning 13..15 into tier 0.
        self.assertEqual([b.block_id for b in q.popleft_n(3)], [13, 14, 15])

        # Next must come from unmapped/uncached blocks (tier 2), NOT incrementing reuse_mapped_allocations.
        before_allocs = a.reuse_mapped_allocations
        unmapped = q.popleft_n(1)[0]
        self.assertEqual(unmapped.block_id, 4)
        self.assertEqual(a.reuse_mapped_allocations, before_allocs)

        status = a.status()
        self.assertTrue(status['reuse_mapped'])
        self.assertEqual(status['reuse_mapped_switches'], 1)
        self.assertEqual(status['reuse_mapped_allocations'], 11)
        self.assertEqual(status['tier_allocations'], (8, 3, 1, 0))

        # Return freed block 2 with a hash while 5 is still free and uncached, then disable reuse_mapped.
        pool.blocks[2].block_hash = 'cached-active-again'
        pool.blocks[5].block_hash = None
        q.append_n([pool.blocks[2]])
        self.assertTrue(a.set_reuse_mapped(False))
        self.assertEqual(a.reuse_mapped_switches, 2)
        # Normal mode prioritizes uncached (block 5, cost=4) over cached (block 2, cost=0).
        picked = q.popleft_n(1)[0]
        self.assertEqual(picked.block_id, 5)
        self.assert_index(pool, a)

    def test_reuse_mapped_prefers_older_cached_prefix_over_hot_cost0(self):
        # Regression: a cost=0 cached block shares pages with active requests
        # and used to outrank old cached prefixes, so hot prefixes were evicted
        # first (prefix hit 72.7% -> 37.7% in the 108-trace replay).
        native_layout = r.Layout([r.Storage('s', 16, 4)], [
            r.BlockSpan('s', group, 0, 1, 1, 16) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        q = pool.free_block_queue
        a = m.PageLocalityAllocator(pool, geometry).install()
        a.set_reuse_mapped(True)
        held = q.popleft_n(7)  # 1,2,3,4 on the null-active page, 5,6,7 cold
        by_id = {b.block_id: b for b in held}
        pool.blocks[1].block_hash = 'hot-cost0'
        pool.blocks[4].block_hash = 'old-cost4'
        # 4 was freed first (oldest); 1 is the freshly freed hot prefix.
        # Keep 5,6,7 allocated so picking 4 cannot turn them into tier-0 holes.
        q.prepend_n([by_id[4]])
        q.append_n([by_id[1]])
        self.assertEqual([b.block_id for b in q.popleft_n(2)], [4, 1])

    def test_reuse_mapped_ignores_density_and_zone_for_cached_blocks(self):
        # Regression: under dense_mode=True and cutoff>0, tie-breaker (-density, zone)
        # must NOT override LRU age for tier-1 cached blocks under reuse_mapped=True.
        native_layout = r.Layout([r.Storage('s', 256, 16)], [
            r.BlockSpan('s', group, 0, 1, 1, 256) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        for block in pool.blocks[1:]:
            block.block_hash = f'cached-{block.block_id}'
        q = pool.free_block_queue
        # Activate blocks across distinct pages to enter dense_mode, with high density on page 0 (low zone)
        # and low density on page 8 (high zone, >= cutoff 128).
        active_ids = list(range(1, 14)) + list(range(16, 256, 16))
        for bid in active_ids:
            q.remove(pool.blocks[bid])
        # Block 129 (high zone, density 1) is freed BEFORE block 14 (low zone, high density 14).
        q.remove(pool.blocks[129])
        q.remove(pool.blocks[14])
        q.prepend_n([pool.blocks[129]])
        q.append_n([pool.blocks[14]])

        a = m.PageLocalityAllocator(pool, geometry, cutoff=128, density=True).install()
        a.set_reuse_mapped(True)
        q.popleft_n(0)
        self.assertTrue(a.dense_mode)
        # Pure LRU among cached blocks: older high-zone block 129 must beat newer low-zone high-density 14.
        picked = q.popleft_n(1)[0]
        self.assertEqual(picked.block_id, 129)
        self.assert_index(pool, a)

    def test_normal_mode_evicts_cached_blocks_in_pure_lru_order(self):
        native_layout = r.Layout([r.Storage('s', 256, 16)], [
            r.BlockSpan('s', group, 0, 1, 1, 256) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        for block in pool.blocks[1:]:
            block.block_hash = f'cached-{block.block_id}'
        q = pool.free_block_queue
        # Page 0 [0..15] is densely active; page 8 [128..143] is idle (cost > 0, density 0, high zone).
        active_ids = list(range(1, 14)) + [b for b in range(16, 256, 16) if b != 128]
        for bid in active_ids:
            q.remove(pool.blocks[bid])
        # Block 129 (high zone, density 0, cost > 0) is freed BEFORE block 14 (low zone, density 14, cost 0).
        q.remove(pool.blocks[129])
        q.remove(pool.blocks[14])
        q.prepend_n([pool.blocks[129]])
        q.append_n([pool.blocks[14]])

        a = m.PageLocalityAllocator(pool, geometry, cutoff=128, density=True).install()
        self.assertFalse(a.reuse_mapped)
        q.popleft_n(0)
        self.assertTrue(a.dense_mode)
        # Pure LRU among cached blocks even in normal mode: older 129 beats newer 14.
        self.assertEqual(q.popleft_n(1)[0].block_id, 129)
        # An uncached block (even high-zone with cost > 0) still beats any cached block.
        pool.evict_blocks([130])
        self.assertEqual(q.popleft_n(1)[0].block_id, 130)
        self.assert_index(pool, a)

    def test_reuse_mapped_random_mutations_match_bruteforce(self):
        pool, a, live = self.fragmented(True)
        a.set_reuse_mapped(True)
        q = pool.free_block_queue
        rng = random.Random(2026)
        for step in range(400):
            if step % 17 == 0 and a.ages:
                bid = rng.choice(list(a.ages))
                pool._reuse_watchers[bid] = object()
            if step % 23 == 0:
                pool._reuse_watchers.clear()
            if step % 29 == 0 and a.ages:
                pool.evict_blocks(rng.sample(list(a.ages), min(4, len(a.ages))))
            if step % 73 == 0:
                a.set_reuse_mapped(not a.reuse_mapped)
            if step % 113 == 0:
                self.assertTrue(pool.reset_prefix_cache())
            q.popleft_n(0)
            expected = min(a.ages, key=a._entry)
            block = q.popleft_n(1)[0]
            self.assertEqual(block.block_id, expected)
            index = rng.randrange(len(live))
            retired = live[index]
            live[index] = block
            retired.block_hash = f'cache-{step}' if step % 3 else None
            (q.append_n if step % 2 else q.prepend_n)([retired])
            self.assert_index(pool, a)
        self.assertEqual(sum(a.tier_allocations),
                         a.reuse_mapped_allocations
                         + a.tier_allocations[2] + a.tier_allocations[3])

    def test_semantic_eviction_order_finished_cold_ttl_pinned(self):
        clock = NS(now=100.0)
        native_layout = r.Layout([r.Storage('s', 16, 4)], [
            r.BlockSpan('s', group, 0, 1, 1, 16) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        for blk in pool.blocks[1:]:
            blk.block_hash = f'cached-{blk.block_id}'
        # Keep blocks 4..15 allocated so only [1, 2, 3] are cached in free queue,
        # plus block 15 freed as uncached.
        q = pool.free_block_queue
        q.popleft_n(15)
        for bid in (1, 2, 3):
            q.append_n([pool.blocks[bid]])
        pool.blocks[4].block_hash = None
        q.append_n([pool.blocks[4]])

        a = m.PageLocalityAllocator(
            pool, geometry, clock=lambda: clock.now).install()
        # 1 is oldest, 2 is middle, 3 is newest; mark 3=finished (rank 0),
        # 1=ttl_pinned (rank 2), 2 stays cold (rank 1), 4=uncached (tier 0).
        a.mark_finished([3])
        a.pin_ttl([1], ttl_s=10.0)

        picked = [b.block_id for b in q.popleft_n(4)]
        self.assertEqual(picked, [4, 3, 2, 1])
        self.assertEqual(a.finished_blocks, set())
        self.assertEqual(a.ttl_pins, {})

    def test_semantic_ttl_pin_lazy_demotion_on_expiry(self):
        clock = NS(now=50.0)
        native_layout = r.Layout([r.Storage('s', 16, 4)], [
            r.BlockSpan('s', group, 0, 1, 1, 16) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        for blk in pool.blocks[1:]:
            blk.block_hash = f'cached-{blk.block_id}'
        q = pool.free_block_queue
        q.popleft_n(15)
        # Free order (oldest -> newest): 1, 2
        q.append_n([pool.blocks[1], pool.blocks[2]])

        a = m.PageLocalityAllocator(
            pool, geometry, clock=lambda: clock.now).install()
        a.pin_ttl([1], ttl_s=5.0)
        # Before expiry, older block 1 is protected -> pop returns cold block 2 first.
        clock.now = 53.0
        self.assertEqual(q.popleft_n(1)[0].block_id, 2)

        # Re-free 2 as newer cold block, advance past expiry (55.0):
        # block 1 lazily demotes back to cold rank 1 and is older than 2 -> 1 beats 2.
        q.append_n([pool.blocks[2]])
        clock.now = 56.0
        self.assertEqual([b.block_id for b in q.popleft_n(2)], [1, 2])
        self.assertEqual(a.status()['ttl_pinned_blocks'], 0)

    def test_semantic_marks_cleared_on_allocation(self):
        clock = NS(now=10.0)
        native_layout = r.Layout([r.Storage('s', 16, 4)], [
            r.BlockSpan('s', group, 0, 1, 1, 16) for group in (0, 1)])
        geometry = m.PageGeometry([native_layout])
        pool = pool_for(geometry)
        for blk in pool.blocks[1:]:
            blk.block_hash = f'cached-{blk.block_id}'
        a = m.PageLocalityAllocator(
            pool, geometry, clock=lambda: clock.now).install()
        a.mark_finished([1])
        a.pin_ttl([2], ttl_s=20.0)
        self.assertEqual(a.status()['finished_blocks'], 1)
        self.assertEqual(a.status()['ttl_pinned_blocks'], 1)
        pool.free_block_queue.remove(pool.blocks[1])
        pool.free_block_queue.remove(pool.blocks[2])
        self.assertEqual(a.finished_blocks, set())
        self.assertEqual(a.ttl_pins, {})


if __name__ == '__main__':
    unittest.main()
