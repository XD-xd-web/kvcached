# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Device-independent residency contracts for native cache layouts.

An engine adapter supplies allocation identities, byte spans and live owners.
No model class, cache-spec class, tensor library or device API belongs here.
Spans describe native views: pages need not tile logical blocks, and groups
may alias an allocation. Ownership changes are atomic on the control thread.
Device completion is a separate owner; removing a request does not complete
the kernels that previously consumed its state.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from collections import Counter, OrderedDict
from itertools import product
from math import prod
from typing import Callable, Iterable, Mapping


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class Storage:
    """One unique native allocation, rounded only at the VMM boundary."""

    key: str
    size_bytes: int
    page_bytes: int

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("Storage needs a non-empty identity")
        _integer(self.size_bytes, "size_bytes", 1)
        _integer(self.page_bytes, "page_bytes", 1)

    @property
    def reservation_bytes(self) -> int:
        return ((self.size_bytes + self.page_bytes - 1)
                // self.page_bytes * self.page_bytes)


@dataclass(frozen=True)
class BlockSpan:
    """A byte interval at offset + block_id * stride for one cache group.

    A logical block may have several spans (K/V, state components, heads,
    virtual kernel blocks). Holes inside a span are conservatively retained.
    group_id identifies an engine cache group, NOT a VMM allocation.
    """

    storage: str
    group_id: int
    offset: int
    stride: int
    length: int
    num_blocks: int

    def __post_init__(self):
        _integer(self.group_id, "group_id")
        _integer(self.offset, "offset")
        _integer(self.stride, "stride", 1)
        _integer(self.length, "length", 1)
        _integer(self.num_blocks, "num_blocks", 1)

    def interval(self, block_id: int) -> tuple[int, int]:
        _integer(block_id, "block_id")
        if block_id >= self.num_blocks:
            raise ValueError(f"Block {block_id} exceeds {self.num_blocks} blocks")
        start = self.offset + block_id * self.stride
        return start, start + self.length


def block_first_spans(*, storage: str, group_id: int, offset: int,
                      shape: tuple[int, ...], strides: tuple[int, ...],
                      itemsize: int, num_blocks: int,
                      max_segments: int = 65536) -> tuple[BlockSpan, ...]:
    """Translate a declared blocks-first native view; never guess its block axis.

    Uses the same blocks-first contract as native vLLM's KVBlockZeroer, also
    covering recurrent-state components. Splitting one scheduler block into
    several kernel blocks preserves each segment's address and stride.
    The adapter must separately account for hidden views or external owners.
    """
    _integer(itemsize, "itemsize", 1)
    _integer(num_blocks, "num_blocks", 1)
    _integer(max_segments, "max_segments", 1)
    if not shape or len(shape) != len(strides):
        raise ValueError("Shape and strides must have the same positive rank")
    for size in shape:
        _integer(size, "dimension", 1)
    for stride in strides:
        _integer(stride, "tensor stride")
    if not strides[0] or shape[0] % num_blocks:
        raise ValueError("View does not expose a positive integral blocks-first axis")
    ratio = shape[0] // num_blocks
    if not ratio:
        raise ValueError("View contains no complete logical blocks")
    block_stride = strides[0] * itemsize
    outer = [d for d in range(1, len(shape))
             if shape[d] > 1 and strides[d] * itemsize >= block_stride]
    inner = [d for d in range(1, len(shape)) if d not in outer]
    count = ratio * prod(shape[d] for d in outer)
    if count > max_segments:
        raise ValueError(f"Native view needs {count} segments; explicit layout adapter required")
    length = itemsize + sum((shape[d] - 1) * strides[d] * itemsize for d in inner)
    result = []
    for indices in product(*(range(shape[d]) for d in outer)):
        outer_offset = sum(index * strides[d] * itemsize for index, d in zip(indices, outer))
        for subblock in range(ratio):
            result.append(BlockSpan(
                storage, group_id, offset + outer_offset + subblock * block_stride,
                block_stride * ratio, length, num_blocks))
    return tuple(result)


class Layout:
    """Validated storage/view graph, independent of page/block geometry ratios."""

    def __init__(self, storages: Iterable[Storage], spans: Iterable[BlockSpan],
                 *, cache_page_entries: int = 65536):
        _integer(cache_page_entries, 'cache_page_entries')
        self.cache_page_entries = cache_page_entries
        # A speculative prefetch expands candidate blocks from another thread
        # while the engine thread keeps using the same immutable geometry.
        self._cache_lock = threading.Lock()
        self._block_pages = OrderedDict()
        self._cached_offsets = 0
        self._cache_hits = 0
        self._cache_misses = 0
        entries = tuple(storages)
        self.storages = {entry.key: entry for entry in entries}
        if not entries or len(entries) != len(self.storages):
            raise ValueError("Allocation identities must be non-empty and unique")
        self.spans = tuple(dict.fromkeys(spans))
        self.groups: dict[int, list[BlockSpan]] = {}
        self.block_counts: dict[int, int] = {}
        represented = set()
        for span in self.spans:
            if span.storage not in self.storages:
                raise ValueError(f"Unknown allocation {span.storage!r}")
            if span.interval(span.num_blocks - 1)[1] > self.storages[span.storage].size_bytes:
                raise ValueError("Native cache view exceeds its backing storage")
            if self.block_counts.setdefault(span.group_id, span.num_blocks) != span.num_blocks:
                raise ValueError("Components of one group disagree on logical block count")
            self.groups.setdefault(span.group_id, []).append(span)
            represented.add(span.storage)
        if represented != self.storages.keys():
            raise ValueError("Every allocation requires an explicit ownership description")

    def describe(self):
        """Serializable immutable geometry; contains no owner or mapping state."""
        return dict(storages=[asdict(s) for s in self.storages.values()],
                    spans=[asdict(s) for s in self.spans])

    def validate_blocks(self, blocks: Iterable[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        result = frozenset(blocks)
        for group, block in result:
            _integer(group, "group_id")
            _integer(block, "block_id")
            if group not in self.groups or block >= self.block_counts[group]:
                raise ValueError(f"Unknown cache group/block {(group, block)!r}")
        return result

    def pages_for(self, blocks: Iterable[tuple[int, int]]) -> dict[str, frozenset[int]]:
        pages: dict[str, set[int]] = {key: set() for key in self.storages}
        for group, block in self.validate_blocks(blocks):
            for key, offsets in self._pages_for_block(group, block):
                pages[key].update(offsets)
        return {key: frozenset(offsets) for key, offsets in pages.items()}

    def _pages_for_block(self, group, block):
        identity = (group, block)
        with self._cache_lock:
            cached = self._block_pages.get(identity)
            if cached is not None:
                self._cache_hits += 1
                self._block_pages.move_to_end(identity)
                return cached
        self._cache_misses += 1
        pages = {}
        for span in self.groups[group]:
            allocation = self.storages[span.storage]
            start, end = span.interval(block)
            first = start // allocation.page_bytes * allocation.page_bytes
            stop = (end + allocation.page_bytes - 1) // allocation.page_bytes * allocation.page_bytes
            pages.setdefault(span.storage, set()).update(range(first, stop, allocation.page_bytes))
        result = tuple((key, frozenset(offsets)) for key, offsets in pages.items())
        size = sum(len(offsets) for _, offsets in result)
        # Geometry is fixed for this validated Layout. Cache only immutable
        # byte offsets, never owners, physical mappings or prefix validity.
        # Bound by offset count as well as the finite group/block domain.
        if size <= self.cache_page_entries:
            with self._cache_lock:
                while self._block_pages and self._cached_offsets + size > self.cache_page_entries:
                    _, removed = self._block_pages.popitem(last=False)
                    self._cached_offsets -= sum(len(offsets) for _, offsets in removed)
                if identity not in self._block_pages:
                    self._block_pages[identity] = result
                    self._cached_offsets += size
        return result

    def cache_status(self):
        return dict(hits=self._cache_hits, misses=self._cache_misses,
                    blocks=len(self._block_pages), page_offsets=self._cached_offsets,
                    max_page_offsets=self.cache_page_entries)


class ResidencyOwners:
    """Retain engine-owned state and in-flight execution independently.

    Adapters publish the native engine's ownership, including cached prefixes
    and copy endpoints. This class does not replace its cache policy. Execution
    owners are released only after their device completion callback succeeds.
    All methods are serialized by the caller's engine/control execution thread.
    """

    def __init__(self, layout: Layout):
        self.layout = layout
        self._owners: dict[str, frozenset[tuple[int, int]]] = {}
        self._executions: dict[str, tuple[frozenset[tuple[int, int]], Callable[[], bool]]] = {}
        self.revision = 0
        self._pages_revision = -1
        self._pages = None
        self._delta_revision = -1
        self._pair_refs = None
        self._page_refs = None
        self.incremental_rebuilds = 0
        self.incremental_updates = 0

    @staticmethod
    def _check_owner(owner: str) -> None:
        if not isinstance(owner, str) or not owner:
            raise ValueError("Owner needs a non-empty identity")

    def replace(self, updates: Mapping[str, Iterable[tuple[int, int]]],
                removed: Iterable[str] = ()) -> None:
        remove = tuple(removed)
        for owner in (*updates, *remove):
            self._check_owner(owner)
        if set(updates).intersection(remove):
            raise ValueError("Cannot remove and replace the same owner")
        validated = {owner: self.layout.validate_blocks(blocks)
                     for owner, blocks in updates.items()}
        current = self._owners.copy()
        for owner in remove:
            if owner not in current:
                raise ValueError(f"Cannot release unknown owner {owner!r}")
            del current[owner]
        current.update(validated)
        if current != self._owners:
            self._owners = current
            self.revision += 1

    def _ensure_page_refcounts(self):
        if self._delta_revision == self.revision:
            return
        pairs = Counter(pair for blocks in self._owners.values() for pair in blocks)
        for execution, _ in self._executions.values():
            pairs.update(execution)
        pages = {key: Counter() for key in self.layout.storages}
        block_pages = self.layout._pages_for_block
        for group, block in pairs:
            for key, offsets in block_pages(group, block):
                pages[key].update(offsets)
        required = {key: frozenset(counts) for key, counts in pages.items()}
        self._pair_refs, self._page_refs = pairs, pages
        self._pages, self._pages_revision = required, self.revision
        self._delta_revision = self.revision
        self.incremental_rebuilds += 1

    def _apply_pair_delta(self, pair_delta: Mapping[tuple[int, int], int],
                          *, new_owners=None) -> None:
        """Apply a validated pair reference-count delta incrementally."""
        page_delta = {key: Counter() for key in self.layout.storages}
        new_pair_counts = {}
        block_pages = self.layout._pages_for_block
        for pair, delta in pair_delta.items():
            if not delta:
                continue
            before = self._pair_refs.get(pair, 0)
            after = before + delta
            if after < 0:
                raise ValueError('Negative logical block reference count')
            new_pair_counts[pair] = after
            if bool(before) != bool(after):
                direction = 1 if after else -1
                for key, offsets in block_pages(pair[0], pair[1]):
                    for offset in offsets:
                        page_delta[key][offset] += direction
        required = dict(self._pages)
        new_page_counts = {}
        for key, changes in page_delta.items():
            changed = None
            for offset, delta in changes.items():
                if not delta:
                    continue
                before = self._page_refs[key].get(offset, 0)
                after = before + delta
                if after < 0:
                    raise ValueError('Negative physical page reference count')
                new_page_counts[key, offset] = after
                if bool(before) != bool(after):
                    if changed is None:
                        changed = set(required[key])
                    if after:
                        changed.add(offset)
                    else:
                        changed.remove(offset)
            if changed is not None:
                required[key] = frozenset(changed)
        # No owner/page changes become visible until every part validates.
        if new_owners is not None:
            self._owners = new_owners
        for pair, count in new_pair_counts.items():
            if count:
                self._pair_refs[pair] = count
            else:
                self._pair_refs.pop(pair)
        for (key, offset), count in new_page_counts.items():
            if count:
                self._page_refs[key][offset] = count
            else:
                self._page_refs[key].pop(offset)
        self.revision += 1
        self._pages, self._pages_revision = required, self.revision
        self._delta_revision = self.revision
        self.incremental_updates += 1

    def apply_delta(self, added: Mapping[str, Iterable[tuple[int, int]]],
                    removed: Mapping[str, Iterable[tuple[int, int]]]) -> None:
        """Atomically update owners and physical-page reference counts.

        A page is required while any logical block (including another owner
        or unfinished execution) still touches it. Legacy replacement
        invalidates the incremental cache and rebuilds it on the next
        nonempty update. This method never maps or unmaps memory.
        """
        if not added and not removed:
            return
        for owner in (*added, *removed):
            self._check_owner(owner)
        gains = {key: self.layout.validate_blocks(value) for key, value in added.items()}
        drops = {key: self.layout.validate_blocks(value) for key, value in removed.items()}
        current = self._owners.copy()
        pair_delta = Counter()
        for key in gains.keys() | drops.keys():
            before = self._owners.get(key, frozenset())
            take, release = gains.get(key, frozenset()), drops.get(key, frozenset())
            if take & release or take & before or not release <= before:
                raise ValueError('Ownership delta disagrees with its baseline')
            after = (before - release) | take
            if after != before:
                current[key] = after
                pair_delta.update(take)
                pair_delta.subtract(release)
        if current == self._owners:
            return
        self._ensure_page_refcounts()
        self._apply_pair_delta(pair_delta, new_owners=current)

    def begin_execution(self, identity: str, blocks: Iterable[tuple[int, int]],
                        completed: Callable[[], bool]) -> None:
        self._check_owner(identity)
        if identity in self._executions or not callable(completed):
            raise ValueError("Execution identity must be unique and completion callable")
        validated = self.layout.validate_blocks(blocks)
        if self._delta_revision == self.revision:
            self._executions[identity] = (validated, completed)
            if validated:
                self._apply_pair_delta({pair: 1 for pair in validated})
            else:
                self.revision += 1
                self._pages_revision = self.revision
                self._delta_revision = self.revision
        else:
            self._executions[identity] = (validated, completed)
            self.revision += 1

    def collect_completed(self) -> int:
        # Query all fences before mutating the ledger; a failed query leaves
        # every execution protected, including those queried earlier.
        done = [key for key, (_, completed) in self._executions.items() if completed()]
        if not done:
            return 0
        if self._delta_revision == self.revision:
            pair_delta = Counter()
            for key in done:
                blocks, _ = self._executions.pop(key)
                pair_delta.subtract(blocks)
            if pair_delta:
                self._apply_pair_delta(pair_delta)
            else:
                self.revision += 1
                self._pages_revision = self.revision
                self._delta_revision = self.revision
        else:
            for key in done:
                del self._executions[key]
            self.revision += 1
        return len(done)

    def required_pages(self) -> dict[str, frozenset[int]]:
        if self._pages_revision == self.revision:
            return dict(self._pages)
        blocks = set().union(*self._owners.values())
        for execution, _ in self._executions.values():
            blocks.update(execution)
        self._pages = self.layout.pages_for(blocks)
        self._pages_revision = self.revision
        return dict(self._pages)

    # Owners that hold live engine state. A caller may only exclude blocks
    # from the evictable prefix set; excluding a block that is still live in
    # any of these owners would unmap data a running request is reading.
    PROTECTED_OWNERS = ('requests', 'null', 'runtime-dummy', 'native-pins',
                        'native-watchers', 'step-io', 'admission')

    def live_blocks(self) -> set[tuple[int, int]]:
        blocks = set().union(*self._owners.values())
        for execution, _ in self._executions.values():
            blocks.update(execution)
        return blocks

    def required_pages_excluding(
            self, excluded_blocks: Iterable[tuple[int, int]]
    ) -> dict[str, frozenset[int]]:
        """Pages to keep when the given blocks are evicted.

        Retirement must be decided on logical owners before it is projected
        onto physical pages: subtracting per-block page sets would also drop a
        page that a live block shares with the evicted one. Blocks still held
        by a protected owner are never excluded, even if the caller asks.
        """
        excluded = self.layout.validate_blocks(excluded_blocks)
        protected: set[tuple[int, int]] = set()
        for owner, blocks in self._owners.items():
            if owner in self.PROTECTED_OWNERS:
                protected.update(blocks)
        for execution, _ in self._executions.values():
            protected.update(execution)
        excluded = excluded - protected
        return self.layout.pages_for(self.live_blocks() - excluded)

    def snapshot(self) -> dict:
        return {"revision": self.revision, "owners": len(self._owners),
                "inflight_executions": len(self._executions),
                "required_pages": {key: sorted(pages) for key, pages in self.required_pages().items()}}
