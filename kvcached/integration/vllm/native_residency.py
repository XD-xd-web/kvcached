# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Read native vLLM ownership without replacing its allocation/cache policy.

The scheduler adapter passes the native group-id decoder explicitly. Keeping
this reader free of framework imports makes its ownership invariants testable
independently of a particular model, device or vLLM installation.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class NativeOwnership:
    version: int
    epoch: int
    num_blocks: int
    num_groups: int
    owners: dict[str, tuple[tuple[int, int], ...]]
    # Current hashes of blocks whose KV pages live on host. The worker restores
    # a block only while this hash still matches the stored copy.
    hashes: dict[int, object] = field(default_factory=dict)


@dataclass(frozen=True)
class NativeOwnershipDelta:
    version: int
    epoch: int
    base_epoch: int
    num_blocks: int
    num_groups: int
    added: dict[str, tuple[tuple[int, int], ...]]
    removed: dict[str, tuple[tuple[int, int], ...]]
    hashes: dict[int, object] = field(default_factory=dict)


class NativeOwnershipEncoder:
    """Read authoritative engine state, sending a full baseline then diffs.

    By default the engine surveys its native managers and block pool. An
    optional mutation journal avoids that survey on unchanged decode steps;
    both modes use the same full-baseline and ordered-delta wire protocol.
    """

    def __init__(self, *, journal=None, verify=False):
        self.epoch = 0
        self._previous = None
        self._layout = None
        self.stats = {}
        self.journal = journal
        self.verify = verify

    def snapshot(self, coordinator, output, *, epoch, decode_group,
                 hashes=None, skip_prefix=None):
        if type(epoch) is not int or epoch != self.epoch + 1:
            raise ValueError('Ownership encoder requires consecutive epochs')
        if self.journal is not None:
            return self._journal_snapshot(coordinator, output, epoch=epoch,
                decode_group=decode_group, hashes=hashes, skip_prefix=skip_prefix)
        count, groups, owners, wanted_hashes = _collect_ownership(
            coordinator, output, epoch=epoch, decode_group=decode_group,
            hashes=hashes, skip_prefix=skip_prefix)
        layout = (count, groups)
        if self._previous is None:
            frame = NativeOwnership(1, epoch, count, groups,
                {key: tuple(sorted(value)) for key, value in owners.items()},
                wanted_hashes)
            emitted = sum(map(len, owners.values()))
        else:
            if layout != self._layout or owners.keys() != self._previous.keys():
                raise ValueError('Ownership encoder layout or owner kinds changed')
            added, removed = {}, {}
            for key, value in owners.items():
                gains = value - self._previous[key]
                drops = self._previous[key] - value
                if gains:
                    added[key] = tuple(sorted(gains))
                if drops:
                    removed[key] = tuple(sorted(drops))
            frame = NativeOwnershipDelta(2, epoch, self.epoch, count, groups,
                                         added, removed, wanted_hashes)
            emitted = sum(map(len, added.values())) + sum(map(len, removed.values()))
            # Cache resets and large prefill changes can make a diff larger
            # than the complete current state. Keep such checkpoints compact.
            full_pairs = sum(map(len, owners.values()))
            if emitted >= full_pairs:
                frame = NativeOwnership(1, epoch, count, groups,
                    {key: tuple(sorted(value)) for key, value in owners.items()},
                    wanted_hashes)
                emitted = full_pairs
        # Commit the sender baseline only after collecting and validating the
        # complete state. Serialized execution delivers these frames in order.
        self._previous = {key: frozenset(value) for key, value in owners.items()}
        self._layout = layout
        self.epoch = epoch
        self.stats = dict(epoch=epoch, version=frame.version,
                          full_pairs=sum(map(len, owners.values())),
                          emitted_pairs=emitted)
        return frame

    def _journal_snapshot(self, coordinator, output, **kwargs):
        changes, wanted = self.journal.prepare(
            coordinator, output, collect=_collect_ownership, **kwargs)
        epoch = kwargs['epoch']
        count, groups = self.journal.num_blocks, self.journal.num_groups
        if self.verify:
            _, _, reference, ref_hashes = _collect_ownership(coordinator, output, **kwargs)
            if changes.materialize() != reference or wanted != ref_hashes:
                raise ValueError('Incremental ownership disagrees with native full survey')
        emitted = sum(map(len, changes.added.values())) + sum(map(len, changes.removed.values()))
        if changes.baseline is not None or emitted >= changes.full_pairs:
            frame = NativeOwnership(1, epoch, count, groups,
                {key: tuple(sorted(value)) for key, value in changes.materialize().items()},
                wanted)
            emitted = changes.full_pairs
        else:
            frame = NativeOwnershipDelta(2, epoch, self.epoch, count, groups,
                {key: tuple(sorted(value)) for key, value in changes.added.items()},
                {key: tuple(sorted(value)) for key, value in changes.removed.items()}, wanted)
        changes.commit()
        self.epoch = epoch
        self._layout = (count, groups)
        self.stats = dict(epoch=epoch, version=frame.version,
                          full_pairs=changes.full_pairs, emitted_pairs=emitted,
                          **changes.stats)
        return frame


def dummy_state_owners(block_counts, num_requests):
    """Conservative native MRV2 dummy-slot contract, independent of cache type.

    Null/padding uses slot zero; stateful dummy requests may use 1..N.
    Protect these slots in every group before native metadata preparation,
    which can itself zero state. The execution fence, not Python return,
    determines when a later scheduler step may retire the backing pages.
    """
    if type(num_requests) is not int or num_requests < 0:
        raise ValueError("Dummy request count must be a nonnegative integer")
    if not block_counts or any(num_requests >= count for count in block_counts.values()):
        raise ValueError("Dummy state slots exceed native cache capacity")
    return tuple((group, block) for group in block_counts
                 for block in range(num_requests + 1))


def snapshot_ownership(coordinator, output, *, epoch: int,
                       decode_group: Callable,
                       hashes: dict | None = None,
                       skip_prefix: set | None = None) -> NativeOwnership:
    count, groups, owners, wanted_hashes = _collect_ownership(
        coordinator, output, epoch=epoch, decode_group=decode_group,
        hashes=hashes, skip_prefix=skip_prefix)
    return NativeOwnership(1, epoch, count, groups,
                           {key: tuple(sorted(value)) for key, value in owners.items()},
                           wanted_hashes)


def _collect_ownership(coordinator, output, *, epoch, decode_group,
                       hashes=None, skip_prefix=None):
    managers = tuple(coordinator.single_type_managers)
    if not managers or epoch < 1:
        raise ValueError("Native residency requires groups and a positive epoch")
    pool = coordinator.block_pool
    if any(manager.block_pool is not pool for manager in managers):
        raise ValueError("Independent native block pools need distinct block identities")
    blocks = pool.blocks
    count = len(blocks)
    groups = len(managers)
    owners = {key: set() for key in
              ("requests", "prefix", "native-pins", "native-watchers", "null", "step-io")}
    attributed = Counter()

    def add(owner, group, block):
        if (type(group) is not int or not 0 <= group < groups
                or type(block) is not int or not 0 <= block < count):
            raise ValueError(f"Invalid native owner group/block {(group, block)!r}")
        owners[owner].add((group, block))

    def all_groups(owner, block):
        for group in range(groups):
            add(owner, group, block)

    for group, manager in enumerate(managers):
        for request_blocks in manager.req_to_blocks.values():
            for block in request_blocks:
                add("requests", group, block.block_id)
                attributed[block.block_id] += 1

    # Refcount zero does NOT mean disposable: prefix hashes and native reuse
    # watchers can still make this block readable by a later request/copy.
    aliases = pool.cached_block_hashes_by_block
    group_cache = {}
    for index, block in enumerate(blocks):
        if block.block_id != index:
            raise ValueError("Native block identity is not indexed by pool position")
        if skip_prefix and index in skip_prefix:
            # Pages of a host-backed prefix are released; publishing it as a
            # prefix owner would make every transition map them again.
            continue
        primary_hash = block.block_hash
        alias_hashes = aliases.get(index)
        if primary_hash is not None:
            group = group_cache.get(primary_hash)
            if group is None:
                group = decode_group(primary_hash)
                group_cache[primary_hash] = group
            add("prefix", group, index)
        if alias_hashes:
            for key in alias_hashes:
                if key == primary_hash:
                    continue
                group = group_cache.get(key)
                if group is None:
                    group = decode_group(key)
                    group_cache[key] = group
                add("prefix", group, index)
        if block.is_null:
            all_groups("null", index)
        elif block.ref_cnt > 0 and block.ref_cnt > attributed[index]:
            # Native manager pins (e.g. CoW staging) do not always belong to a
            # request table. Retain all possible views until native unpinning.
            all_groups("native-pins", index)
    for block in pool._reuse_watchers:
        all_groups("native-watchers", block)
    # Native zero/copy kernels can address components of every cache group,
    # even if the destination will eventually belong to only one group.
    for block in output.new_block_ids_to_zero or ():
        all_groups("step-io", block)
    for copy in output.kv_cache_block_copies or ():
        all_groups("step-io", copy.src_block_id)
        all_groups("step-io", copy.dst_block_id)
    # Only blocks scheduled this step may be restored: handing every offloaded
    # block to the worker would pull the whole host cache back every step.
    requested_blocks = {block for _group, block in owners['requests']}
    wanted_hashes = {block_id: value
                     for block_id, value in (hashes or {}).items()
                     if block_id in requested_blocks}
    return count, groups, owners, wanted_hashes
