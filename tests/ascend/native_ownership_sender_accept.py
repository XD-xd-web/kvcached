# SPDX-License-Identifier: Apache-2.0
"""CPU metadata acceptance against installed vLLM, without an NPU context.

Run with the deployment's vLLM/Ascend dependencies available. The optional
microbenchmark measures sender snapshot CPU time, not model throughput.
"""

import argparse
import json
import statistics
import time
from types import SimpleNamespace as NS

import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_group_id, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager, MambaManager, SlidingWindowManager)
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec

from kvcached.integration.vllm.native_ownership_journal import NativeOwnershipJournal
from kvcached.integration.vllm.native_residency import (
    NativeOwnershipEncoder, snapshot_ownership)
from kvcached.native_locality import PageGeometry, PageLocalityAllocator
from kvcached.residency import BlockSpan, Layout, Storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark-steps', type=int, default=0)
    parser.add_argument('--with-locality', action='store_true')
    args = parser.parse_args()
    pool = BlockPool(256, enable_caching=True, hash_block_size=16)
    specs = [FullAttentionSpec(16, num_kv_heads=2, head_size=8, dtype=torch.bfloat16),
             SlidingWindowSpec(16, num_kv_heads=2, head_size=8,
                               dtype=torch.bfloat16, sliding_window=32),
             MambaSpec(16, shapes=((2, 8),), dtypes=(torch.float32,),
                       mamba_cache_mode='align')]
    managers = [cls(spec, block_pool=pool, enable_caching=True,
                    kv_cache_group_id=i, scheduler_block_size=16)
                for i, (cls, spec) in enumerate(zip(
                    [FullAttentionManager, SlidingWindowManager, MambaManager], specs))]
    coordinator = NS(block_pool=pool, single_type_managers=tuple(managers))
    if args.with_locality:
        layout = Layout([Storage('kv', 4096, 64)], [
            BlockSpan('kv', group, 0, 16, 12, 256) for group in range(3)])
        PageLocalityAllocator(pool, PageGeometry([layout]), 128, density=True).install()
    index = NativeOwnershipJournal(coordinator)
    encoder = NativeOwnershipEncoder(journal=index, verify=True)
    output = NS(new_block_ids_to_zero=[], kv_cache_block_copies=[])
    delivered = {}
    checked = 0

    def check():
        nonlocal delivered, checked
        kwargs = dict(epoch=encoder.epoch + 1, decode_group=get_group_id)
        expected = snapshot_ownership(coordinator, output, **kwargs)
        frame = encoder.snapshot(coordinator, output, **kwargs)
        if frame.version == 1:
            delivered = {k: set(v) for k, v in frame.owners.items()}
        else:
            for k, v in frame.removed.items():delivered[k].difference_update(v)
            for k, v in frame.added.items():delivered[k].update(v)
        assert delivered == {k: set(v) for k, v in expected.owners.items()}
        assert frame.hashes == expected.hashes
        checked += 1

    check()
    for tokens in [1, 16, 17, 32, 33, 48, 49, 64]:
        for manager in managers:
            manager.remove_skipped_blocks('r', max(0, tokens - 1))
            manager.allocate_new_blocks('r', tokens, tokens)
        check()
    # Exercise the real partial-prefix CoW and native pin/reference APIs.
    manager = managers[0]
    source = manager.req_to_blocks['r'][0]
    destination = pool.get_new_blocks(1)[0]
    manager._apply_cow('r', 0, source, destination)
    output.kv_cache_block_copies = [NS(src_block_id=source.block_id,
                                       dst_block_id=destination.block_id)]
    check()
    pool.unpin_blocks((source, destination), on_reuse=lambda block: None)
    manager.take_pending_cow_copies()
    output.kv_cache_block_copies = []
    check()
    key = make_block_hash_with_group_id(b'j' * 32, 0)
    alias = make_block_hash_with_group_id(b'a' * 32, 1)
    pool._insert_block_hash(key, destination, num_tokens=16)
    pool._insert_block_hash(alias, destination, num_tokens=16)
    check()
    target = pool.get_new_blocks(1)[0]
    pool.move_block_hashes(destination, target)
    check()
    # Real cold-prefix eviction must enter the observed low-level hash removal.
    assert target.block_hash is not None
    pool.evict_blocks({target.block_id});check()
    assert not any(pair[1] == target.block_id for pair in delivered['prefix'])
    pool.free_blocks(iter([target]));check()
    for manager in managers:manager.free('r')
    check()
    pool.get_new_blocks(1)
    block = next(b for b in pool.blocks if not b.is_null and b.ref_cnt)
    pool.free_blocks([block]);check()
    assert pool.reset_prefix_cache();check()
    assert pool.get_num_free_blocks() == 255
    result = {'passed':True, 'scope':'real installed vLLM metadata on CPU, no NPU context',
              'manager_types':[type(m).__name__ for m in managers],
              'page_locality':args.with_locality, 'evict_blocks_verified':True,
              'differential_frames':checked, 'full_scans':index.full_scans}
    if args.benchmark_steps:
        result['microbenchmark'] = benchmark(args.benchmark_steps)
    print('NATIVE_OWNERSHIP_SENDER_ACCEPT ' + json.dumps(result))


def benchmark(steps):
    pool = BlockPool(4369, enable_caching=True, hash_block_size=16)
    spec = FullAttentionSpec(16, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
    managers = tuple(FullAttentionManager(spec, pool, True, i, 16) for i in range(4))
    coordinator = NS(block_pool=pool, single_type_managers=managers)
    index = NativeOwnershipJournal(coordinator)
    fast = NativeOwnershipEncoder(journal=index)
    survey = NativeOwnershipEncoder()
    for rid in range(64):
        for group, manager in enumerate(managers):
            manager.req_to_blocks[str(rid)].extend(pool.get_new_blocks(16 if group == 0 else 1))
    for block in pool.blocks[1:]:
        pool._insert_block_hash(make_block_hash_with_group_id(
            block.block_id.to_bytes(32, 'big'), block.block_id % 4), block, num_tokens=16)
    output = NS(new_block_ids_to_zero=[], kv_cache_block_copies=[])
    timings = {'full_survey_diff':[], 'journal_diff':[]}
    fast.snapshot(coordinator, output, epoch=1, decode_group=get_group_id)
    survey.snapshot(coordinator, output, epoch=1, decode_group=get_group_id)
    for epoch in range(2, steps + 2):
        # Alternate order to reduce a systematic warm-cache ordering effect.
        order = [('full_survey_diff', survey), ('journal_diff', fast)]
        if epoch % 2:order.reverse()
        for name, encoder in order:
            started = time.perf_counter_ns()
            encoder.snapshot(coordinator, output, epoch=epoch, decode_group=get_group_id)
            timings[name].append((time.perf_counter_ns() - started) / 1e6)
    return {'scope':'unchanged sender snapshot CPU only, not end-to-end or mutation cost',
            'blocks':4369, 'groups':4, 'requests':64, 'steps':steps,
            'milliseconds':{k:{'median':statistics.median(v), 'mean':statistics.mean(v)}
                            for k,v in timings.items()},
            'journal_stats':fast.stats}


if __name__ == '__main__':main()
