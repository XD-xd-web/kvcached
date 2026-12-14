# SPDX-License-Identifier: Apache-2.0
"""Observe native metadata mutations without changing block allocation policy."""

from collections import Counter, defaultdict
from functools import wraps


def _list_mutation(method):
    @wraps(method)
    def mutate(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            # extend/sort can partially mutate before an iterator/key raises.
            self._changed()
    return mutate


class _RequestBlocks(list):
    def __init__(self, values, changed):
        super().__init__(values)
        self._changed = changed

    append = _list_mutation(list.append)
    extend = _list_mutation(list.extend)
    insert = _list_mutation(list.insert)
    pop = _list_mutation(list.pop)
    remove = _list_mutation(list.remove)
    clear = _list_mutation(list.clear)
    reverse = _list_mutation(list.reverse)
    sort = _list_mutation(list.sort)
    __setitem__ = _list_mutation(list.__setitem__)
    __delitem__ = _list_mutation(list.__delitem__)
    __iadd__ = _list_mutation(list.__iadd__)
    __imul__ = _list_mutation(list.__imul__)


_MISSING = object()


class _RequestTable(defaultdict):
    """Native request lists remain ordinary mutable lists with a dirty notice."""
    def __init__(self, dirty, group):
        super().__init__(list)
        self._dirty = dirty
        self._group = group

    def __missing__(self, key):
        self[key] = []
        return self[key]

    def __setitem__(self, key, value):
        current = self.get(key, _MISSING)
        if current is not value:
            value = _RequestBlocks(value, lambda: self._notice(key))
        super().__setitem__(key, value)
        self._notice(key)

    def _notice(self, key):
        self._dirty.add((self._group, key))

    def __delitem__(self, key):
        super().__delitem__(key)
        self._notice(key)

    def pop(self, key, default=_MISSING):
        if key not in self:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value = super().pop(key)
        self._notice(key)
        return value

    def popitem(self):
        key, value = super().popitem()
        self._notice(key)
        return key, value

    def clear(self):
        for key in self:
            self._notice(key)
        super().clear()

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self


class _Changes:
    def __init__(self, journal, *, baseline=None, added=None, removed=None,
                 requests=None, counts=None, attributed=None, skip=(), io=(),
                 checked_blocks=0, checked_requests=0, checked_request_blocks=0):
        self.journal = journal
        self.baseline = baseline
        self.added = added or {}
        self.removed = removed or {}
        self.requests = requests or {}
        self.counts = counts or Counter()
        self.attributed = attributed or Counter()
        self.skip = frozenset(skip)
        self.io = set(io)
        self.stats = dict(sender_incremental=True,
                          full_scans=journal.full_scans,
                          checked_blocks=checked_blocks,
                          checked_requests=checked_requests,
                          checked_request_blocks=checked_request_blocks)
        self.full_pairs = (sum(map(len, baseline.values())) if baseline is not None
                           else journal.full_pairs + sum(map(len, self.added.values()))
                           - sum(map(len, self.removed.values())))

    def materialize(self):
        if self.baseline is not None:
            return self.baseline
        return {key: (value - self.removed.get(key, set()))
                | self.added.get(key, set())
                for key, value in self.journal.owners.items()}

    def commit(self):
        j = self.journal
        if self.baseline is not None:
            j.owners = self.baseline
            j.requests = self.requests
            j.counts = self.counts
            j.attributed = self.attributed
        else:
            for key, values in self.removed.items():
                j.owners[key].difference_update(values)
            for key, values in self.added.items():
                j.owners[key].update(values)
            for key, value in self.requests.items():
                if value:
                    j.requests[key] = value
                else:
                    j.requests.pop(key, None)
            for target, delta in ((j.counts, self.counts),
                                  (j.attributed, self.attributed)):
                for key, amount in delta.items():
                    target[key] += amount
                    if not target[key]:
                        del target[key]
        j.skip = self.skip
        j.io = self.io
        j.full_pairs = self.full_pairs
        j.dirty_requests.clear()
        j.dirty_blocks.clear()
        j.rebuild = False


class NativeOwnershipJournal:
    """Index one synchronous native pool through its metadata mutation APIs.

    Install before the first request. Request tables/lists are observed, while
    hash dictionaries, blocks, queues and their allocation decisions are left
    intact. Pool method wrappers only record blocks consumed or returned by
    the original operation. Reset/checkpoint paths may survey the whole pool.
    """
    def __init__(self, coordinator):
        self.coordinator = coordinator
        self.managers = tuple(coordinator.single_type_managers)
        self.pool = coordinator.block_pool
        self.blocks = self.pool.blocks
        self.num_blocks = len(self.blocks)
        self.num_groups = len(self.managers)
        required = ('get_new_blocks', 'touch', 'free_blocks', 'unpin_blocks',
                    '_notify_reuse', '_insert_block_hash',
                    '_remove_cached_block_hashes', 'reset_prefix_cache')
        if (not self.managers or len({id(m) for m in self.managers}) != self.num_groups
                or any(m.block_pool is not self.pool or m.req_to_blocks
                       for m in self.managers)
                or any(not callable(getattr(self.pool, name, None))
                       for name in required)):
            raise ValueError('Ownership journal needs an unused native pool and mutation APIs')
        if getattr(self.pool, '_kvcached_ownership_journal', None) is not None:
            raise ValueError('Ownership journal is already installed')
        self.dirty_requests = set()
        self.dirty_blocks = set()
        self.tables = tuple(_RequestTable(self.dirty_requests, group)
                            for group in range(self.num_groups))
        self.hooks = {}
        self.owners = self.requests = self.counts = self.attributed = None
        self.skip = self.io = frozenset()
        self.full_pairs = self.full_scans = 0
        self.rebuild = True
        for manager, table in zip(self.managers, self.tables):
            manager.req_to_blocks = table
        self._install_pool_hooks()
        self.pool._kvcached_ownership_journal = self

    def _note(self, blocks):
        for block in blocks:
            self.dirty_blocks.add(block.block_id)
            yield block

    def _hook(self, name, wrapper):
        self.hooks[name] = wrapper
        setattr(self.pool, name, wrapper)

    def _install_pool_hooks(self):
        original = self.pool.get_new_blocks

        @wraps(original)
        def allocate(*args, **kwargs):
            result = original(*args, **kwargs)
            for _ in self._note(result):
                pass
            return result
        self._hook('get_new_blocks', allocate)

        # Preserve one-pass iterable consumption for release/watch callbacks.
        for name, parameter in [('free_blocks', 'ordered_blocks'),
                                ('unpin_blocks', 'blocks'),
                                ('_notify_reuse', 'blocks')]:
            self._hook_iterable(name, parameter)

        touch = self.pool.touch

        @wraps(touch)
        def touched(blocks):
            # touch's native contract is a sequence; retain that contract.
            blocks = tuple(self._note(blocks))
            return touch(blocks)
        self._hook('touch', touched)

        for name, index in [('_insert_block_hash', 1),
                            ('_remove_cached_block_hashes', 0)]:
            self._hook_hash(name, index)
        reset = self.pool.reset_prefix_cache

        @wraps(reset)
        def reset_cache(*args, **kwargs):
            result = reset(*args, **kwargs)
            if result:
                self.rebuild = True
            return result
        self._hook('reset_prefix_cache', reset_cache)

    def _hook_iterable(self, name, parameter):
        original = getattr(self.pool, name)

        @wraps(original)
        def changed(*args, **kwargs):
            if args:
                args = (self._note(args[0]), *args[1:])
            else:
                kwargs[parameter] = self._note(kwargs[parameter])
            return original(*args, **kwargs)
        self._hook(name, changed)

    def _hook_hash(self, name, index):
        original = getattr(self.pool, name)

        @wraps(original)
        def changed(*args, **kwargs):
            block = args[index] if len(args) > index else kwargs['block']
            try:
                return original(*args, **kwargs)
            finally:
                self.dirty_blocks.add(block.block_id)
        self._hook(name, changed)

    def _validate(self, coordinator):
        if (coordinator is not self.coordinator
                or coordinator.block_pool is not self.pool
                or len(coordinator.single_type_managers) != self.num_groups
                or any(a is not b for a, b in zip(
                    coordinator.single_type_managers, self.managers))
                or self.pool.blocks is not self.blocks
                or len(self.blocks) != self.num_blocks
                or any(m.block_pool is not self.pool or m.req_to_blocks is not t
                       or t.default_factory is not list
                       for m, t in zip(self.managers, self.tables))
                or any(getattr(self.pool, name) is not hook
                       for name, hook in self.hooks.items())):
            raise ValueError('Native ownership journal metadata or hooks changed')

    def _block_id(self, block):
        bid = block.block_id
        if (type(bid) is not int or not 0 <= bid < self.num_blocks
                or self.blocks[bid] is not block):
            raise ValueError('Invalid native request block identity')
        return bid

    def prepare(self, coordinator, output, *, epoch, decode_group, collect,
                hashes=None, skip_prefix=None):
        self._validate(coordinator)
        skip = frozenset(skip_prefix or ())
        io = set()
        for bid in output.new_block_ids_to_zero or ():
            io.update((g, bid) for g in range(self.num_groups))
        for copy in output.kv_cache_block_copies or ():
            io.update((g, bid) for g in range(self.num_groups)
                      for bid in (copy.src_block_id, copy.dst_block_id))
        if any(type(b) is not int or not 0 <= b < self.num_blocks for _, b in io):
            raise ValueError('Invalid native step-io block')
        if self.rebuild:
            count, groups, owners, wanted = collect(
                coordinator, output, epoch=epoch, decode_group=decode_group,
                hashes=hashes, skip_prefix=skip)
            self.full_scans += 1
            if (count, groups) != (self.num_blocks, self.num_groups):
                raise ValueError('Native ownership journal layout changed')
            requests, counts, attributed = {}, Counter(), Counter()
            for group, table in enumerate(self.tables):
                for rid, blocks in table.items():
                    value = Counter(self._block_id(b) for b in blocks)
                    if value:
                        requests[group, rid] = value
                    counts.update({(group, b): n for b, n in value.items()})
                    attributed.update(value)
            return _Changes(self, baseline=owners, requests=requests, counts=counts,
                            attributed=attributed, skip=skip, io=io,
                            checked_blocks=count, checked_requests=len(requests),
                            checked_request_blocks=sum(attributed.values())), wanted

        requests, counts, attributed = {}, Counter(), Counter()
        checked_request_blocks = 0
        for key in self.dirty_requests:
            group, rid = key
            blocks = self.tables[group].get(rid, ())
            checked_request_blocks += len(blocks)
            new = Counter(self._block_id(b) for b in blocks)
            old = self.requests.get(key, {})
            requests[key] = new
            for bid in new.keys() | old.keys():
                amount = new[bid] - old.get(bid, 0)
                counts[group, bid] += amount
                attributed[bid] += amount
        added, removed = {}, {}

        def change(kind, before, after):
            gains, drops = after - before, before - after
            if gains:
                added.setdefault(kind, set()).update(gains)
            if drops:
                removed.setdefault(kind, set()).update(drops)

        for pair, amount in counts.items():
            before = self.counts[pair]
            after = before + amount
            if after < 0:
                raise ValueError('Native request reference count underflow')
            change('requests', {pair} if before else set(), {pair} if after else set())
        dirty = (self.dirty_blocks | set(attributed) | (self.skip ^ skip)
                 | {b for _, b in self.io | io})
        for bid in dirty:
            if type(bid) is not int or not 0 <= bid < self.num_blocks:
                raise ValueError('Invalid native dirty block')
            block = self.blocks[bid]
            if block.block_id != bid:
                raise ValueError('Native block identity is not indexed by pool position')
            prefix = set()
            if bid not in skip:
                keys = self.pool.cached_block_hashes_by_block.get(bid, ())
                if block.block_hash is not None:
                    keys = (*keys, block.block_hash)
                for key in keys:
                    group = decode_group(key)
                    if type(group) is not int or not 0 <= group < self.num_groups:
                        raise ValueError('Invalid native prefix group')
                    prefix.add((group, bid))
            refs = self.attributed[bid] + attributed[bid]
            pinned = (bid not in skip and not block.is_null
                      and block.ref_cnt > 0 and block.ref_cnt > refs)
            for kind, present in [('prefix', prefix),
                                  ('native-pins', pinned),
                                  ('native-watchers', bid in self.pool._reuse_watchers),
                                  ('null', bid not in skip and block.is_null)]:
                before = {(g, bid) for g in range(self.num_groups)
                          if (g, bid) in self.owners[kind]}
                after = (present if kind == 'prefix' else
                         {(g, bid) for g in range(self.num_groups)} if present else set())
                change(kind, before, after)
        change('step-io', self.io, io)
        wanted = {bid: value for bid, value in (hashes or {}).items()
                  if self.attributed[bid] + attributed[bid] > 0}
        return _Changes(self, added=added, removed=removed, requests=requests,
                        counts=counts, attributed=attributed, skip=skip, io=io,
                        checked_blocks=len(dirty),
                        checked_requests=len(self.dirty_requests),
                        checked_request_blocks=checked_request_blocks), wanted
