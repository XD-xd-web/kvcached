# SPDX-License-Identifier: Apache-2.0
"""Free-block placement using validated native physical-page projections.

This changes allocation/eviction preference only. Worker ownership and device
completion remain the authority for mapping and retirement.
"""

from collections import Counter
import heapq
import time


class PageGeometry:
    def __init__(self, layouts):
        if not layouts:
            raise ValueError('Page locality requires worker layouts')
        first = layouts[0]
        for other in layouts[1:]:
            if (other.storages != first.storages
                    or set(other.spans) != set(first.spans)
                    or other.block_counts != first.block_counts):
                raise ValueError('TP ranks disagree on page geometry')
        counts = set(first.block_counts.values())
        if len(counts) != 1:
            raise ValueError('Page locality requires one native block domain')
        self.num_blocks = counts.pop()
        self.keys = []
        self.weights = []
        self.block_pages = []
        self.neighbors = []
        identities = {}
        groups = tuple(first.groups)
        for block in range(self.num_blocks):
            pages = first.pages_for(((groups[0], block),))
            if any(first.pages_for(((group, block),)) != pages
                   for group in groups[1:]):
                raise ValueError('Cache groups need identical block-to-page projections')
            projected = []
            for key, offsets in pages.items():
                for offset in sorted(offsets):
                    identity = (key, offset)
                    page = identities.get(identity)
                    if page is None:
                        page = len(self.keys)
                        identities[identity] = page
                        self.keys.append(identity)
                        self.weights.append(first.storages[key].page_bytes)
                        self.neighbors.append(set())
                    projected.append(page)
                    self.neighbors[page].add(block)
            self.block_pages.append(tuple(projected))
        self.neighbors = tuple(frozenset(x) for x in self.neighbors)
        self.block_pages = tuple(self.block_pages)


class PageLocalityAllocator:
    """Prefer blocks adding the fewest non-evictable physical page bytes.

    Allocated native blocks and reuse watchers define the placement hint.
    Native queue membership, hashes and refcounts are otherwise unchanged.
    Reuse uncached blocks first (ordered by physical growth, density, zone
    and LRU) so idle allocation does not repeatedly erase cached prefixes;
    cached blocks are always evicted in pure LRU order.
    """

    def __init__(self, pool, geometry, cutoff=0, *, density=False, clock=None):
        self.pool, self.geometry, self.cutoff = pool, geometry, int(cutoff)
        self._clock = clock or time.monotonic
        self.finished_blocks = set()
        self.ttl_pins = {}
        self._ttl_expiry_heap = []
        self.queue = queue = pool.free_block_queue
        if len(pool.blocks) != geometry.num_blocks:
            raise ValueError('Native pool and page geometry disagree')
        for index, block in enumerate(pool.blocks):
            if block.block_id != index:
                raise ValueError('Native block IDs must index the pool')
        for name in ('remove', 'popleft_n', 'append', 'append_n', 'prepend_n'):
            if not callable(getattr(queue, name, None)):
                raise ValueError('Page locality requires the native intrusive free queue')
        self.ages = {}
        head, tail = queue.fake_free_list_head, queue.fake_free_list_tail
        block = head.next_free_block
        while block is not tail:
            if (block is None or block.block_id in self.ages
                    or len(self.ages) >= geometry.num_blocks
                    or not 0 <= block.block_id < geometry.num_blocks
                    or block.is_null):
                raise ValueError('Invalid native free queue')
            self.ages[block.block_id] = len(self.ages)
            block = block.next_free_block
        if len(self.ages) != queue.num_free_blocks:
            raise ValueError('Native free queue count mismatch')
        self.watchers = self._watchers()
        protected = (set(range(geometry.num_blocks)) - self.ages.keys()) | self.watchers
        self.active = Counter(page for bid in protected for page in geometry.block_pages[bid])
        self.protected_count = len(protected)
        self.active_bytes = sum(geometry.weights[p] for p, count in self.active.items() if count)
        self.density_enabled = bool(density)
        self.dense_mode = False
        self.densities = {}
        self.mode_switches = 0
        self.reuse_mapped = False
        self.reuse_mapped_switches = 0
        self.reuse_mapped_allocations = 0
        self.tier_allocations = [0, 0, 0, 0]
        self.logical_block_bytes = sum(geometry.weights) / geometry.num_blocks
        # An isolated block can touch many partially filled layer pages. Allow
        # for those boundaries before diagnosing avoidable fragmentation.
        self.boundary_bytes = 2 * max(sum(geometry.weights[p] for p in pages)
                                      for pages in geometry.block_pages)
        self.costs = {bid: self._cost(bid) for bid in self.ages}
        self.versions = [0] * geometry.num_blocks
        self.heap = []
        self.front, self.back = -1, len(self.ages)
        self.allocations = self.zero_growth = self.predicted_bytes = self.compactions = 0
        self.cold_pages = self.cold_blocks = 0
        for bid in self.ages:
            self._push(bid)

    def _watchers(self):
        ids = set(getattr(self.pool, '_reuse_watchers', ()))
        if any(type(bid) is not int or not 0 <= bid < self.geometry.num_blocks for bid in ids):
            raise ValueError('Invalid native reuse watcher')
        return ids

    def _cached(self, bid):
        aliases = getattr(self.pool, 'cached_block_hashes_by_block', None)
        return int(self.pool.blocks[bid].block_hash is not None
                   or (aliases is not None and bool(aliases.get(bid))))

    def _tier(self, bid):
        cached = self._cached(bid)
        if not self.reuse_mapped:
            return cached
        # Keep one cached class ordered by LRU age. Splitting cached blocks by
        # page cost ranks hot prefixes (cost 0, pages still shared with active
        # requests) ahead of old cold prefixes and evicts them first, which
        # collapsed the prefix-cache hit rate from 72.7% to 37.7% in replay.
        if cached:
            return 1
        return 0 if self.costs[bid] == 0 else 2

    def _cost(self, bid):
        return sum(self.geometry.weights[p] for p in self.geometry.block_pages[bid]
                   if not self.active[p])

    def _semantic_rank(self, bid, now=None):
        """Return 3-tier eviction rank for cached blocks: finished(0) < cold(1) < ttl_pinned(2)."""
        if bid in self.finished_blocks:
            return 0
        expire = self.ttl_pins.get(bid)
        if expire is not None:
            current = self._clock() if now is None else now
            if current < expire:
                return 2
            self.ttl_pins.pop(bid, None)
        return 1

    def mark_finished(self, block_ids):
        """Prioritize blocks of completed workflows for early eviction."""
        changed = False
        for raw_id in block_ids:
            bid = int(raw_id)
            if not 0 <= bid < self.geometry.num_blocks:
                continue
            self.ttl_pins.pop(bid, None)
            if bid not in self.finished_blocks:
                self.finished_blocks.add(bid)
                if bid in self.ages:
                    self._push(bid)
                    changed = True
        if changed:
            self._compact()

    def pin_ttl(self, block_ids, ttl_s):
        """Soft-pin cached blocks in HBM until expiry (evicted only as last resort)."""
        ttl = float(ttl_s)
        if ttl <= 0.0:
            self.clear_semantic_marks(block_ids)
            return
        expire = self._clock() + ttl
        changed = False
        for raw_id in block_ids:
            bid = int(raw_id)
            if not 0 <= bid < self.geometry.num_blocks:
                continue
            self.finished_blocks.discard(bid)
            prev = self.ttl_pins.get(bid, 0.0)
            if expire > prev:
                self.ttl_pins[bid] = expire
                heapq.heappush(self._ttl_expiry_heap, (expire, bid))
            if bid in self.ages:
                self._push(bid)
                changed = True
        if changed:
            self._compact()

    def _expire_ttl_pins(self, now):
        """Demote expired TTL-pinned blocks back to cold LRU before heap pop."""
        changed = False
        while self._ttl_expiry_heap and self._ttl_expiry_heap[0][0] <= now:
            _exp, bid = heapq.heappop(self._ttl_expiry_heap)
            cur = self.ttl_pins.get(bid)
            if cur is None or cur > now:
                continue
            self.ttl_pins.pop(bid, None)
            if bid in self.ages:
                self.versions[bid] += 1
                heapq.heappush(self.heap, self._entry(bid, now))
                changed = True
        if changed:
            self._compact()

    def clear_semantic_marks(self, block_ids):
        """Drop finished/TTL semantic hints for the given blocks."""
        changed = False
        for raw_id in block_ids:
            bid = int(raw_id)
            had_fin = bid in self.finished_blocks
            self.finished_blocks.discard(bid)
            had_pin = self.ttl_pins.pop(bid, None) is not None
            if (had_fin or had_pin) and bid in self.ages:
                self._push(bid)
                changed = True
        if changed:
            self._compact()

    def _entry(self, bid, now=None):
        zone = int(self.cutoff > 0 and bid >= self.cutoff)
        density = self.densities[bid] if self.dense_mode else 0
        cost = self.costs[bid]
        tier = self._tier(bid)
        pure_lru = tier == 1
        sem = self._semantic_rank(bid, now) if pure_lru else 0
        # Cached blocks are ordered by semantic tier (finished < cold < ttl_pinned)
        # and pure LRU age within each tier; ignore physical cost, density, and zone.
        key_cost = 0 if pure_lru else cost
        key_tie = (sem, 0) if pure_lru else (-density, zone)
        return (tier, key_cost, key_tie,
                self.ages[bid], bid, self.versions[bid], cost)

    def set_reuse_mapped(self, enabled):
        """Prefer reusing mapped cold prefix pages over unmapped blocks."""
        enabled = bool(enabled)
        if enabled == self.reuse_mapped:
            return False
        self.reuse_mapped = enabled
        self.reuse_mapped_switches += 1
        self.heap = [self._entry(bid) for bid in self.ages]
        heapq.heapify(self.heap)
        return True

    def _push(self, bid):
        self.versions[bid] += 1
        heapq.heappush(self.heap, self._entry(bid))

    def _change(self, bid, direction):
        changes = Counter()
        density_changes = Counter()
        self.protected_count += direction
        for page in self.geometry.block_pages[bid]:
            before = self.active[page]
            after = before + direction
            if after < 0:
                raise RuntimeError('Negative page placement reference')
            self.active[page] = after
            crossed = bool(before) != bool(after)
            if crossed:
                self.active_bytes += self.geometry.weights[page] * (1 if after else -1)
            if not crossed and not self.dense_mode:
                continue
            delta = -self.geometry.weights[page] if after else self.geometry.weights[page]
            for neighbor in self.geometry.neighbors[page]:
                if neighbor in self.ages:
                    if crossed:
                        changes[neighbor] += delta
                    if self.dense_mode:
                        density_changes[neighbor] += direction
        for neighbor in changes.keys() | density_changes.keys():
            self.costs[neighbor] += changes[neighbor]
            if self.dense_mode:
                self.densities[neighbor] += density_changes[neighbor]
            self._push(neighbor)

    def _refresh_density_mode(self):
        logical = self.protected_count * self.logical_block_bytes
        threshold = (1.4 if self.dense_mode else 1.7) * logical + self.boundary_bytes
        enabled = self.density_enabled and self.active_bytes > threshold
        if enabled == self.dense_mode:
            return
        self.dense_mode = enabled
        self.mode_switches += 1
        self.densities = ({bid: sum(self.active[p] for p in self.geometry.block_pages[bid])
                           for bid in self.ages} if enabled else {})
        self.heap = [self._entry(bid) for bid in self.ages]
        heapq.heapify(self.heap)

    def _refresh_watchers(self):
        current = self._watchers()
        for bid in self.watchers - current:
            if bid in self.ages:
                self._change(bid, -1)
        for bid in current - self.watchers:
            if bid in self.ages:
                self._change(bid, 1)
        self.watchers = current

    def _allocated(self, block):
        bid = block.block_id
        self.finished_blocks.discard(bid)
        self.ttl_pins.pop(bid, None)
        if bid not in self.ages:  # Original bulk methods can call wrapped single methods.
            return
        del self.ages[bid]
        self.costs.pop(bid)
        self.densities.pop(bid, None)
        self.versions[bid] += 1
        if bid not in self.watchers:
            self._change(bid, 1)

    def _freed(self, block, front=False):
        bid = block.block_id
        if bid not in self.ages and bid not in self.watchers:
            self._change(bid, -1)
        if front:
            self.front -= 1
            age = self.front
        else:
            age = self.back
            self.back += 1
        self.ages[bid] = age
        self.costs[bid] = self._cost(bid)
        if self.dense_mode:
            self.densities[bid] = sum(self.active[p] for p in self.geometry.block_pages[bid])
        self._push(bid)
        self._compact()

    def _compact(self):
        if len(self.heap) > max(64, 4 * len(self.ages)):
            self.heap = [self._entry(bid) for bid in self.ages]
            heapq.heapify(self.heap)
            self.compactions += 1

    def install(self):
        queue = self.queue
        original_remove = queue.remove

        def remove(block):
            original_remove(block)
            self._allocated(block)
        queue.remove = remove

        for name, front in (('append', False), ('prepend', True)):
            original = getattr(queue, name, None)
            if original is not None:
                def single(block, _original=original, _front=front):
                    _original(block)
                    self._freed(block, _front)
                setattr(queue, name, single)
        for name, front in (('append_n', False), ('prepend_n', True)):
            original = getattr(queue, name)
            def bulk(blocks, _original=original, _front=front):
                _original(blocks)
                for block in reversed(blocks) if _front else blocks:
                    self._freed(block, _front)
            setattr(queue, name, bulk)
        original_pop = getattr(queue, 'popleft', None)
        if original_pop is not None:
            def popleft():
                block = original_pop()
                self._allocated(block)
                return block
            queue.popleft = popleft

        def page_local_popleft_n(n):
            if type(n) is not int or n < 0 or n > queue.num_free_blocks:
                raise ValueError('Invalid native free-block demand')
            self._refresh_watchers()
            self._refresh_density_mode()
            now = self._clock()
            if self._ttl_expiry_heap:
                self._expire_ttl_pins(now)
            chosen = []
            for _ in range(n):
                while self.heap:
                    entry = heapq.heappop(self.heap)
                    bid = entry[4]
                    if bid not in self.ages or entry[5] != self.versions[bid]:
                        continue
                    tier_now = self._tier(bid)
                    if entry[0] != tier_now:
                        self._push(bid)
                        continue
                    if tier_now == 1 and entry[2][0] != self._semantic_rank(bid, now):
                        self.versions[bid] += 1
                        heapq.heappush(self.heap, self._entry(bid, now))
                        continue
                    break
                else:
                    raise RuntimeError('Page locality index lost native free blocks')
                block = self.pool.blocks[bid]
                original_remove(block)
                self.allocations += 1
                self.zero_growth += int(entry[6] == 0)
                self.predicted_bytes += entry[6]
                self.reuse_mapped_allocations += int(
                    self.reuse_mapped and entry[0] < 2)
                if self.reuse_mapped and 0 <= entry[0] < 4:
                    self.tier_allocations[entry[0]] += 1
                self._allocated(block)
                chosen.append(block)
            self._compact()
            return chosen
        queue.popleft_n = page_local_popleft_n

        original_evict = getattr(self.pool, 'evict_blocks', None)
        if original_evict is not None:
            def evict(ids):
                original_evict(ids)
                for bid in ids:
                    if bid in self.ages:
                        self._push(bid)
                self._compact()
            self.pool.evict_blocks = evict
        original_reset = getattr(self.pool, 'reset_prefix_cache', None)
        if original_reset is not None:
            def reset(*args, **kwargs):
                result = original_reset(*args, **kwargs)
                if result:
                    self.heap = [self._entry(bid) for bid in self.ages]
                    heapq.heapify(self.heap)
                return result
            self.pool.reset_prefix_cache = reset
        return self

    def select_cold(self, candidates, limit):
        """Prefer complete physical pages requiring fewer cold block evictions.

        Selection is a hint; the worker still checks all owners and fences.
        Return fewer blocks rather than split a selected page at the limit.
        The caller can retain its ordinary eviction policy when none fit.
        """
        self._refresh_watchers()
        eligible = (set(candidates) & self.ages.keys()) - self.watchers
        refs = {}
        for bid in eligible:
            for page in self.geometry.block_pages[bid]:
                if not self.active[page]:
                    refs.setdefault(page, set()).add(bid)
        # A caller can exclude host-backed or otherwise protected prefixes.
        # Do not advertise their shared page as a complete eviction candidate.
        refs = {p: ids for p, ids in refs.items()
                if not any(self._cached(b) and b not in eligible
                           for b in self.geometry.neighbors[p])}
        versions = Counter()
        heap = []
        def push(page):
            ids = refs[page]
            versions[page] += 1
            if ids:
                high = int(not self.cutoff or not all(b >= self.cutoff for b in ids))
                heapq.heappush(heap, (len(ids), high, max(self.ages[b] for b in ids),
                                      page, versions[page]))
        for page in refs:
            push(page)
        chosen = set()
        while heap and len(chosen) < limit:
            count, _, _, page, version = heapq.heappop(heap)
            if versions[page] != version or not refs[page]:
                continue
            if count > limit - len(chosen):
                continue
            take = set(refs[page])
            chosen.update(take)
            changed = {p for bid in take for p in self.geometry.block_pages[bid] if p in refs}
            for other in changed:
                refs[other].difference_update(take)
                push(other)
            self.cold_pages += 1
        self.cold_blocks += len(chosen)
        return sorted(chosen, key=self.ages.__getitem__)

    def status(self):
        return dict(blocks=self.geometry.num_blocks, pages=len(self.geometry.keys),
                    allocations=self.allocations, zero_growth=self.zero_growth,
                    predicted_new_bytes=self.predicted_bytes, heap_entries=len(self.heap),
                    free_blocks=len(self.ages), compactions=self.compactions,
                    protected_blocks=self.protected_count, active_page_bytes=self.active_bytes,
                    projected_logical_bytes=self.protected_count * self.logical_block_bytes,
                    density_enabled=self.density_enabled, dense_mode=self.dense_mode,
                    density_mode_switches=self.mode_switches,
                    reuse_mapped=self.reuse_mapped,
                    reuse_mapped_switches=self.reuse_mapped_switches,
                    reuse_mapped_allocations=self.reuse_mapped_allocations,
                    tier_allocations=tuple(self.tier_allocations),
                    finished_blocks=len(self.finished_blocks),
                    ttl_pinned_blocks=sum(
                        1 for exp in self.ttl_pins.values()
                        if self._clock() < exp),
                    cold_page_selections=self.cold_pages, cold_blocks=self.cold_blocks)
