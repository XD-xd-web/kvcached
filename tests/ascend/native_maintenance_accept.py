# SPDX-License-Identifier: Apache-2.0
"""NPU acceptance for bounded, synchronous orphan-page retirement."""

import json


def main():
    import torch
    import torch_npu  # noqa: F401
    from kvcached import vmm_ops
    from kvcached.integration.vllm import native_gate
    from kvcached.integration.vllm.native_storage import NativeStorageArena
    from kvcached.residency import BlockSpan, Layout, ResidencyOwners, Storage

    torch.npu.set_device(0)
    page = 2 << 20
    arena = NativeStorageArena('npu:0', vmm_ops, torch.npu.synchronize,
                               page_bytes=page, lazy=True)
    first, second = arena.allocate(4 * page), arena.allocate(2 * page)
    arena.ensure(arena.residency.full())
    first.fill_(93)
    second.fill_(77)
    owners = ResidencyOwners(Layout(
        [Storage('0', 4 * page, page), Storage('1', 2 * page, page)],
        [BlockSpan('0', 0, 0, page // 2, page // 2, 8),
         BlockSpan('1', 1, 0, page // 2, page // 2, 4)]))
    owners.replace({'requests': [(0, 1)],
                    'prefix': [(0, 0), (0, 2), (1, 2)]})
    native_gate.install(arena, owners)
    retired = []
    try:
        # Transfer one prefix to a live request and release another prefix
        # that shares a physical page with a different live logical block.
        owners.apply_delta({'requests': [(1, 2)]}, {})
        owners.apply_delta({}, {'prefix': [(1, 2)]})
        owners.apply_delta({}, {'prefix': [(0, 0)]})
        for _ in range(4):
            retired.append(native_gate.reclaim_unowned(page))
            assert retired[-1] in (0, page), retired
            assert bool((first[:2 * page] == 93).all().item())
            assert bool((second[page:] == 77).all().item())
        assert sum(retired) == 3 * page, retired
        owners.apply_delta({'prefix': [(0, 0)]}, {})
        # Removing the prefix block that shares a page with a request must
        # retain that page and its original NPU contents.
        assert native_gate.reclaim_unowned(page, [0]) == 0
        assert bool((first[:2 * page] == 93).all().item())
        assert bool((second[page:] == 77).all().item())
        owners.apply_delta({}, {'requests': [(0, 1)]})
        assert native_gate.reclaim_unowned(page) == 0
        assert bool((first[:page] == 93).all().item())
        owners.apply_delta({}, {'prefix': [(0, 0)]})
        assert native_gate.reclaim_unowned(page) == page
        assert bool((first[page:2 * page] == 93).all().item())
        assert bool((second[page:] == 77).all().item())
        # Once every old owner is gone, reusing the page creates fresh zeroed
        # storage. The other, still-owned pages must retain their contents.
        owners.apply_delta({'requests': [(0, 1)]}, {})
        arena.ensure(owners.required_pages())
        assert bool((first[:page] == 0).all().item())
        assert bool((first[page:2 * page] == 93).all().item())
        assert bool((second[page:] == 77).all().item())
        assert arena._retire_thread is None
        print('NATIVE_MAINTENANCE_ACCEPT ' + json.dumps(dict(
            passed=True, retired_bytes=retired, active_marker=93,
            prefix_marker=77, mapped_bytes=arena.residency.status()['mapped_bytes'],
            background_retirement=False,
            ownership_incremental_updates=owners.incremental_updates,
            ownership_incremental_rebuilds=owners.incremental_rebuilds)), flush=True)
    finally:
        native_gate.clear()


if __name__ == '__main__':
    main()
