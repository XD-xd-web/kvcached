# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native tensor storage substitution; view construction stays in the engine.

The scoped dispatch intercepts only byte-buffer allocation by Ascend's native
KV allocator. It never changes process-wide torch allocation or rewrites model
views. Explicit metadata validation follows allocation before elastic use.
"""

import json
import math
import os
import threading
import time
from uuid import uuid4

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from kvcached.physical_residency import PhysicalResidency
from kvcached.capacity_relief import ensure_with_allocator_relief
from kvcached.errors import MapQuarantinedError, StateConsistencyError, QuarantinedResizeError
from kvcached.residency import Layout, Storage, block_first_spans
from kvcached.residency_cache import SparePageCache


def _lcm(a: int, b: int) -> int:
    return a // math.gcd(a, b) * b


def _plan_one_page(storage_bytes, block_bytes, granularity, group_units,
                   target_model_bytes, cap_bytes):
    """Pick one storage's page size from its block geometry.

    ``group_units`` is the number of per-layer pages one logical block
    touches: tensors can pack several layers (layer-outermost), so counting
    tensors alone understates the model-level granularity.
    """
    gran = max(1, int(granularity))
    if storage_bytes <= 0 or block_bytes <= 0:
        return gran
    if block_bytes < gran:
        # Exact sub-granularity divisors (e.g. 64 KiB-1 MiB linear states)
        # already pack cleanly inside one VMM page; promoting them would
        # over-pack unrelated logical blocks onto one physical page.
        if gran % block_bytes == 0:
            return gran
        # Misaligned sub-granularity strides (e.g. 1.125 MiB in Qwen3.6 TP=2)
        # straddle 2 MiB boundaries; align to lcm(block_bytes, gran) when small.
        unit = _lcm(block_bytes, gran)
        if unit > cap_bytes or unit > storage_bytes or unit // block_bytes > 32:
            return gran
        return unit
    unit = _lcm(block_bytes, gran)
    if unit > cap_bytes or unit > storage_bytes:
        return gran
    per_storage_target = max(unit,
                             int(target_model_bytes) // max(1, group_units))
    k = max(1, int(round(per_storage_target / unit)))
    k = min(k, max(1, int(cap_bytes) // unit),
            max(1, int(storage_bytes) // unit))
    return unit * k


def plan_storage_page_sizes(kv_cache_config, granularity,
                            target_model_bytes=192 << 20,
                            cap_bytes=32 << 20):
    """Plan a page size per raw KV storage before the engine allocates them.

    A logical block touches one storage per attention layer. Pages must tile
    block_stride exactly, otherwise a page at a block boundary is mapped for
    one live block. The minimal tiling unit is lcm(block_stride, granularity);
    the page is a multiple of it chosen so the per-group storages land near
    the target model-level granularity. Storages whose unit exceeds the cap,
    or that are too small, keep the VMM granularity.
    """
    tensors = list(getattr(kv_cache_config, 'kv_cache_tensors', []) or [])
    num_blocks = int(getattr(kv_cache_config, 'num_blocks', 0) or 0)
    groups = list(getattr(kv_cache_config, 'kv_cache_groups', []) or [])
    layer_to_tensor = {}
    for idx, tensor in enumerate(tensors):
        for name in (getattr(tensor, 'layers', []) or []):
            layer_to_tensor[name] = idx
    tensor_group = {}
    for group_id, group in enumerate(groups):
        for name in (getattr(group, 'layer_names', []) or []):
            idx = layer_to_tensor.get(name)
            if idx is not None:
                tensor_group[idx] = group_id
    tensor_layers = {
        idx: max(1, len(getattr(tensor, 'layers', []) or []))
        for idx, tensor in enumerate(tensors)
    }
    # A logical block touches one page per layer. Tensors can pack several
    # layers, so the multiplier is the layer count, not the tensor count.
    group_units = {}
    for idx, group_id in tensor_group.items():
        group_units[group_id] = (group_units.get(group_id, 0)
                                 + tensor_layers[idx])
    default_units = sum(tensor_layers.values()) or max(1, len(tensors))
    rows = []
    for idx, tensor in enumerate(tensors):
        size = int(getattr(tensor, 'size', 0) or 0)
        stride = int(getattr(tensor, 'block_stride', 0) or 0)
        if stride <= 0 and num_blocks > 0:
            stride = max(1, size // num_blocks)
        group_id = tensor_group.get(idx)
        units = group_units.get(group_id, default_units)
        page = _plan_one_page(size, stride, granularity, units,
                              target_model_bytes, cap_bytes)
        rows.append(dict(index=idx, size_bytes=size, block_bytes=stride,
                         group=group_id, tensor_layers=tensor_layers[idx],
                         group_units=units, page_bytes=page))
    # Model-level granularity: sum over (tensor, layer) of its page bytes.
    model_level = {}
    for row in rows:
        key = row['group'] if row['group'] is not None else -1
        model_level[key] = (model_level.get(key, 0)
                            + row['page_bytes'] * row['tensor_layers'])
    return dict(granularity=int(granularity), pages=[r['page_bytes'] for r in rows],
                storages=rows, num_blocks=num_blocks,
                model_level_bytes_by_group=model_level)


class NativeStorageArena:
    def __init__(self, device, operations, synchronize, page_bytes=2 * 1024 * 1024,
                 *, lazy=False):
        self.device = torch.device(device)
        self.operations = operations
        self.page_bytes = page_bytes
        self.lazy = lazy
        # Optional per-storage page sizes (heterogeneous KV page policy).
        self._page_policy = None
        self._page_policy_index = 0
        # Container PID namespaces can assign identical PIDs to independent
        # engines sharing this physical device and budget file.
        self.instance_name = f'native-residency-{os.getpid()}-{uuid4().hex}'
        self.raw = {}
        self.spare_cache = None
        self.spare_retries = 0
        self.profile_enabled = os.getenv('KVCACHED_NATIVE_PROFILE') == '1'
        self.profile = {}
        # Periodic stage dump: the profile is otherwise only visible through a
        # status RPC, so a throughput run has no attribution at all.
        try:
            self.profile_dump_s = float(os.getenv(
                'KVCACHED_NATIVE_PROFILE_DUMP_S', '60'))
        except ValueError:
            self.profile_dump_s = 60.0
        if self.profile_enabled and self.profile_dump_s > 0:
            threading.Thread(target=self._profile_loop, name='native-profile',
                             daemon=True).start()
        self._complete = synchronize
        self.residency = PhysicalResidency(
            operations, self._synchronize, self._initialize,
            fatal_errors=(MapQuarantinedError, StateConsistencyError, QuarantinedResizeError),
            timed=self._timed if self.profile_enabled else None)
        self._initialized = False
        self.capacity_relief_attempts = 0
        self.last_capacity_relief = None
        # A speculative prepare runs on its own thread while the engine executes
        # the previous step. Serialize every residency mutation so the ledger,
        # the VMM pool and the spare cache stay consistent.
        self._lock = threading.RLock()
        # Background retirement: growth maps only what the engine requires;
        # pages that lost their owner are fenced and unmapped by this thread,
        # so the engine loop never waits on a device-wide completion.
        # Off by default: an asynchronous unmap can race an in-flight kernel
        # and fault the device (507011). Retirement belongs to the synchronous
        # pressure transition; the idle reclaimer stays an opt-in experiment.
        self.retire_async = os.getenv('KVCACHED_NATIVE_RETIRE_ASYNC', '0') == '1'
        try:
            self.retire_interval_s = max(0.05, float(os.getenv(
                'KVCACHED_NATIVE_RETIRE_INTERVAL_S', '0.5')))
        except ValueError:
            self.retire_interval_s = 0.5
        try:
            self.retire_utilization = float(os.getenv(
                'KVCACHED_NATIVE_RETIRE_UTILIZATION', '0.95'))
        except ValueError:
            self.retire_utilization = 0.95
        try:
            self.idle_reclaim_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_IDLE_RECLAIM_S', '2.0')))
        except ValueError:
            self.idle_reclaim_s = 2.0
        self._last_activity = time.monotonic()
        try:
            self.retire_target = float(os.getenv(
                'KVCACHED_NATIVE_RETIRE_TARGET', '0.7'))
        except ValueError:
            self.retire_target = 0.7
        try:
            self.retire_grace_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_RETIRE_GRACE_S', '3.0')))
        except ValueError:
            self.retire_grace_s = 3.0
        # Admission publishes a new candidate set every step. Retiring pages
        # the moment they leave one set would unmap what the next admission
        # maps again, so keep a short grace window of recently published sets.
        self._recent_targets = []
        try:
            self.retire_batch_bytes = max(2 * 1024 * 1024, int(os.getenv(
                'KVCACHED_NATIVE_RETIRE_BATCH_BYTES', str(4 * 1024 * 1024))))
        except ValueError:
            self.retire_batch_bytes = 4 * 1024 * 1024
        self._latest_required = None
        self._retire_thread = None
        self._retire_start_lock = threading.Lock()
        self._retire_stop = threading.Event()
        self.retire_chunks = 0
        self.retired_bytes_async = 0
        self._last_retire_ns = 0
        self._retire_report_at = 0.0

    def _profile_loop(self):
        while True:
            time.sleep(self.profile_dump_s)
            try:
                rows = {name: dict(calls=row['calls'],
                                   ms=round(row['host_ns'] / 1e6, 1))
                        for name, row in list(self.profile.items())}
                retire = None
                get_retire = getattr(self.operations, 'vmm_retire_stats', None)
                if get_retire is not None:
                    try:
                        retire = {k: int(v) for k, v in get_retire(False).items()}
                    except Exception:  # noqa: BLE001
                        retire = None
                print('KVCACHED_NATIVE_PROFILE_DUMP ' + json.dumps(
                    dict(instance=self.instance_name, stages=rows,
                         mapped_bytes=self.residency.status()['mapped_bytes'],
                         retire=retire)),
                    flush=True)
            except Exception:
                pass

    def _timed(self, name, function, *args):
        if not self.profile_enabled:
            return function(*args)
        start = time.perf_counter_ns()
        try:
            return function(*args)
        finally:
            row = self.profile.setdefault(name, dict(calls=0, host_ns=0))
            row['calls'] += 1
            row['host_ns'] += time.perf_counter_ns() - start

    def _synchronize(self):
        return self._timed('completion_fence', self._complete)

    def _allocator_snapshot(self):
        free, total = torch.npu.mem_get_info()
        return dict(free=free, total=total, allocated=torch.npu.memory_allocated(),
                    reserved=torch.npu.memory_reserved(),
                    physical_budget=self.operations.physical_budget_state(),
                    mapped_bytes=self.residency.status()['mapped_bytes'])

    def _release_unused_allocator(self):
        torch.npu.empty_cache()
        # Grants normally sample at most once per second. A capacity rejection
        # may have just refreshed that sample before empty_cache returned real
        # memory, so the immediate bounded retry must request a fresh sample.
        # Concurrent sampling can still win; grants retain all normal limits.
        self.operations.recalibrate_physical_budget()

    def _report_capacity_relief(self, event):
        self.capacity_relief_attempts += 1
        self.last_capacity_relief = event
        print('KVCACHED_NATIVE_CAPACITY_RELIEF ' + json.dumps(
            dict(instance=self.instance_name, device=str(self.device), **event)), flush=True)

    def ensure(self, desired):
        with self._lock:
            return self._timed('ensure_with_relief', ensure_with_allocator_relief,
                self.residency, desired, self._release_unused_allocator,
                self._allocator_snapshot, self._report_capacity_relief)

    def prefetch(self, desired):
        """Map pages only; never fenced, never initialized, never retired."""
        with self._lock:
            return self._timed('prefetch', self.residency.prefetch, desired)

    def grow(self, desired, *, publish=True):
        """Map required pages only; no fence and no retirement on this path.

        ``publish`` updates the set the background reclaimer must preserve.
        Admission publishes because it knows every candidate the next
        allocation may touch; the execute path does not, so its narrower owner
        set must not unmap candidates that admission just prepared.
        """
        with self._lock:
            desired = self.residency._validate(desired)
            if publish or self._latest_required is None:
                self._latest_required = desired
                self._remember_target(desired)
            self._start_retire_thread()
            return self._timed('grow', self.residency.ensure, desired)

    def _remember_target(self, target):
        now = time.monotonic()
        if self.retire_grace_s > 0:
            deadline = now + self.retire_grace_s
            self._recent_targets.append((deadline, target))
            if len(self._recent_targets) > 32:
                self._recent_targets = [
                    (deadline, pages) for deadline, pages in self._recent_targets
                    if deadline > now][-16:]

    def _protected_target(self):
        """Latest owners plus every set published inside the grace window."""
        now = time.monotonic()
        protected = {key: set() for key in self.residency.mapped}
        if self.retire_grace_s > 0:
            self._recent_targets = [
                (deadline, pages) for deadline, pages in self._recent_targets
                if deadline > now]
            for _, pages in self._recent_targets:
                for key, offsets in pages.items():
                    protected[key] |= offsets
        for key, offsets in (self._latest_required or {}).items():
            protected[key] |= offsets
        return protected

    def defer_retire(self, desired):
        """Publish the current owner set for the background reclaimer."""
        with self._lock:
            self._latest_required = self.residency._validate(desired)
            self._start_retire_thread()

    def _start_retire_thread(self):
        if not self.retire_async or self._retire_thread is not None:
            return
        with self._retire_start_lock:
            if self._retire_thread is not None:
                return
            thread = threading.Thread(target=self._retire_loop,
                                      name='native-retire', daemon=True)
            self._retire_thread = thread
            thread.start()

    def _retire_loop(self):
        """Release unowned pages off the engine loop, one bounded chunk at a time."""
        while not self._retire_stop.wait(self.retire_interval_s):
            if not self._retirement_due():
                continue
            # Drain a few bounded chunks per tick, yielding between them so a
            # step that needs the lock never waits behind a long drain.
            for _ in range(8):
                try:
                    if self._retire_once() <= 0:
                        break
                except Exception as error:  # retirement retries next tick
                    print('KVCACHED_NATIVE_RETIRE_FAILED ' + repr(error)[:200],
                          flush=True)
                    break
                if self._retire_target_met():
                    break
                if self._retire_stop.wait(0.01):
                    return

    def note_activity(self):
        """Mark that the engine is executing; retirement is idle work.

        Retiring during active decoding unmaps the free blocks the next
        admission maps again, so the backlog only drains when the engine has
        been quiet for ``idle_reclaim_s``. A nearly exhausted budget still
        forces an emergency pass.
        """
        self._last_activity = time.monotonic()

    def _retirement_due(self):
        now = time.monotonic()
        idle = now - self._last_activity >= self.idle_reclaim_s
        threshold = self.retire_utilization
        if threshold <= 0:
            return True
        try:
            state = self.operations.physical_budget_state()
        except Exception:
            return idle
        budget = int(state.get('budget_bytes', 0) or 0)
        charged = int(state.get('charged_bytes', 0) or 0)
        if budget <= 0:
            return idle
        return idle or charged >= budget * threshold

    def _retire_target_met(self):
        """Stop draining once headroom is back, not merely below the trigger.

        Retiring only down to the trigger point leaves the next growth burst
        to cross it again; the target keeps a working margin between passes.
        """
        target = self.retire_target
        if target <= 0:
            return False
        try:
            state = self.operations.physical_budget_state()
        except Exception:
            return False
        budget = int(state.get('budget_bytes', 0) or 0)
        charged = int(state.get('charged_bytes', 0) or 0)
        return budget > 0 and charged <= budget * target

    def _retire_once(self):
        with self._lock:
            if self._latest_required is None:
                return 0
            target = self._protected_target()
            chunk = self._select_retire_chunk(target, self.retire_batch_bytes)
            if not any(chunk.values()):
                return 0
            started = time.perf_counter_ns()
            reclaimed = self._timed('retire_async', self.residency.reclaim,
                                    target, chunk)
            self._last_retire_ns = time.perf_counter_ns() - started
        self.retire_chunks += 1
        self.retired_bytes_async += int(reclaimed)
        now = time.monotonic()
        if now - self._retire_report_at >= 30:
            self._retire_report_at = now
            print('KVCACHED_NATIVE_RETIRE_STATS ' + json.dumps(dict(
                chunks=self.retire_chunks,
                retired_bytes=self.retired_bytes_async,
                last_ns=self._last_retire_ns,
                mapped_bytes=sum(
                    len(pages) * self.residency.storages[key].page_bytes
                    for key, pages in self.residency.mapped.items()))),
                flush=True)
        return reclaimed

    def _select_retire_chunk(self, target, limit):
        # Eligible page sets must name every storage, exactly like targets.
        chunk = {key: set() for key in self.residency.mapped}
        total = 0
        for key, mapped in self.residency.mapped.items():
            extra = mapped - target[key]
            if not extra:
                continue
            page_bytes = self.residency.storages[key].page_bytes
            take = []
            for page in sorted(extra):
                take.append(page)
                total += page_bytes
                if total >= limit:
                    break
            if take:
                chunk[key] = set(take)
            if total >= limit:
                break
        return chunk

    def reclaim_unowned(self, required, limit_bytes):
        """Retire a bounded batch at a serialized scheduler boundary.

        Keep every current owner, including cached prefixes and shared pages.
        This path never maps pages or starts a background retirement thread.
        PhysicalResidency.reclaim fences prior device work before unmapping.
        """
        if type(limit_bytes) is not int or limit_bytes <= 0:
            raise ValueError('Retirement limit must be a positive integer')
        with self._lock:
            required = self.residency._validate(required)
            chunk = self._select_retire_chunk(required, limit_bytes)
            return self._timed('reclaim_unowned', self.residency.reclaim,
                               required, chunk)

    def offload_pages(self, pages=None, budget_bytes=None):
        """Copy selected KV pages to pinned host memory and release them.

        ``pages`` restricts the swap to the callers' page set (normally the
        blocks held by in-flight requests, which eviction cannot free); the
        default swaps everything mapped. Pages outside the selection stay
        resident. ``budget_bytes`` bounds the pinned host allocation: a swap
        that would exceed it is refused (returns None) instead of being
        truncated, because a half-swapped active set cannot resume.

        The scheduler keeps its block metadata when the sleep hook asks for
        prefix retention, so the pages can come back byte-identical; the arena
        alone cannot reattach them to blocks. Host copies stay with the caller
        until restore_pages().
        """
        with self._lock:
            source = self.residency.mapped if pages is None else pages
            # Plan by the bytes actually backed by the tensor. The last page of
            # an allocation need not be full: page_bytes is a VMM granularity,
            # not the tensor length.
            plan = {}
            total = 0
            for key, page_set in source.items():
                tensor = self.raw.get(key)
                storage = self.residency.storages.get(key)
                if tensor is None or storage is None:
                    continue
                limit = int(tensor.numel()) * int(tensor.element_size())
                wanted = set(page_set) & set(self.residency.mapped.get(key, ()))
                chunks = []
                for offset in sorted(wanted):
                    chunk = min(int(storage.page_bytes), limit - offset)
                    if chunk <= 0:
                        continue
                    chunks.append((offset, chunk))
                if not chunks:
                    continue
                size = sum(chunk for _offset, chunk in chunks)
                if budget_bytes is not None and total + size > budget_bytes:
                    print('KVCACHED_KV_OFFLOAD_BUDGET ' + json.dumps(dict(
                        requested=total + size, budget=int(budget_bytes))),
                        flush=True)
                    return None
                plan[key] = chunks
                total += size
            # Host buffers are packed by actual chunk length and each page
            # records its host offset, so tail pages cannot shift later ones.
            saved = {}
            for key, chunks in plan.items():
                tensor = self.raw[key]
                size = sum(chunk for _offset, chunk in chunks)
                try:
                    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                except Exception:  # noqa: BLE001
                    host = torch.empty(size, dtype=torch.uint8)
                records = []
                cursor = 0
                for offset, chunk in chunks:
                    host[cursor:cursor + chunk].copy_(
                        tensor[offset:offset + chunk])
                    records.append((offset, cursor, chunk))
                    cursor += chunk
                saved[key] = (records, host)
            if saved:
                # Every copy above is synchronous, so the selected pages can
                # retire in one fenced transition; the rest stay resident.
                selected = {key: {offset for offset, _chunk in chunks}
                            for key, chunks in plan.items()}
                remaining = {key: set(mapped) - selected.get(key, set())
                             for key, mapped in self.residency.mapped.items()}
                eligible = {key: set(selected.get(key, set()))
                            for key in self.residency.mapped}
                self.residency.reclaim(remaining, eligible=eligible)
            return saved

    def restore_pages(self, saved):
        """Map and reload the pages captured by offload_pages()."""
        if not saved:
            return 0
        with self._lock:
            # A partial snapshot is valid: only the storages this call
            # offloaded are restored. Every registered key is still sent so
            # the residency contract can validate the snapshot.
            desired = {key: set() for key in self.residency.storages}
            for key, (records, _host) in saved.items():
                desired[key] = {offset for offset, _host_offset, _chunk
                                in records}
            self.residency.ensure(desired)
            restored = 0
            for key, (records, host) in saved.items():
                tensor = self.raw.get(key)
                if tensor is None:
                    continue
                for offset, host_offset, chunk in records:
                    tensor[offset:offset + chunk].copy_(
                        host[host_offset:host_offset + chunk])
                    restored += chunk
            return restored

    def transition(self, desired, *, spare_bytes=0, limit_bytes=None, keep=()):
        with self._lock:
            return self._timed('transition', self._transition, desired, spare_bytes,
                               limit_bytes, keep)

    def _transition(self, desired, spare_bytes, limit_bytes, keep=()):
        # Validation and the device fence happen before retirement. Preserve
        # allocator relief for clean growth failures after unowned pages retire.
        desired = self.residency._validate(desired)
        if keep:
            keep = self.residency._validate(keep)
            # Speculatively mapped pages are not required yet, but retiring
            # them here would throw away the work the prefetcher just did.
            protected = {key: desired[key] | keep[key] for key in desired}
        else:
            protected = desired
        if spare_bytes:
            if self.spare_cache is None:
                self.spare_cache = SparePageCache()
            target = self.spare_cache.select(self.residency.storages,
                self.residency.mapped, protected, spare_bytes, limit_bytes)
        else:
            if self.spare_cache is not None:
                self.spare_cache.clear()
            target = protected
        # Serialized residency owns the mapping ledger. An unchanged target
        # needs neither a VMM operation nor another pair of full page walks.
        # Validate first so poisoned state and invalid offsets still fail.
        # Prefetch maps without initializing, so pages it speculatively backed
        # still need ensure() when they become required even if the mapping
        # is already in place. Spare and other kept pages stay untouched.
        pending = any(self.residency.uninitialized[key] & desired[key]
                      for key in desired)
        if (not pending
                and all(target[key] == self.residency.mapped[key]
                        for key in target)):
            return dict(reclaimed_bytes=0, grown_bytes=0)
        # Only real spare-cache pages take the drop-spares retry path; pages
        # kept from retirement for a speculative prefetch are not spares and
        # must not require a spare cache to exist.
        has_spares = bool(spare_bytes) and self.spare_cache is not None and any(
            set(target[key]) - desired[key] for key in desired)
        reclaimed = self._timed('reclaim', self.residency.reclaim, target)
        if has_spares:
            try:
                # Do not flush the torch allocator while disposable spare
                # pages could satisfy our own growth. Drop those first.
                # Initialize only the required set: spare and prefetched pages
                # are already zeroed or intentionally left to their consumer.
                grown = self._timed('ensure_with_spares', self.residency.ensure, desired)
            except RuntimeError as error:
                if self.residency.poisoned or not str(error).startswith('capacity_exhausted:'):
                    raise
                self.spare_retries += 1
                self.spare_cache.clear()
                reclaimed += self._timed('reclaim', self.residency.reclaim, desired)
                grown = self.ensure(desired)
        else:
            grown = self.ensure(desired)
        return dict(reclaimed_bytes=reclaimed, grown_bytes=grown)

    def _initialize(self, key, pages):
        return self._timed('initialize_enqueue', self._initialize_pages, key, pages)

    def _initialize_pages(self, key, pages):
        storage = self.residency.storages[key]
        runs = []
        for offset in sorted(pages):
            if runs and runs[-1][1] == offset:
                runs[-1][1] += storage.page_bytes
            else:
                runs.append([offset, offset + storage.page_bytes])
        for start, end in runs:
            self.raw[key][start:min(end, storage.size_bytes)].zero_()

    def set_page_policy(self, pages):
        self._page_policy = [int(page) for page in pages] or None
        self._page_policy_index = 0

    def allocate(self, size):
        if not self._initialized:
            self.operations.init_kvcached(str(self.device), self.page_bytes, False,
                                          self.instance_name)
            self._initialized = True
        pool_id = len(self.raw)
        page_bytes = self.page_bytes
        if self._page_policy is not None:
            if self._page_policy_index >= len(self._page_policy):
                raise RuntimeError("storage page policy exhausted")
            page_bytes = self._page_policy[self._page_policy_index]
            self._page_policy_index += 1
        if os.getenv('KVCACHED_STORAGE_PAGE_POLICY') == '1':
            print('KVCACHED_STORAGE_ALLOC ' + json.dumps(dict(
                pool_id=pool_id, size_bytes=int(size),
                page_bytes=int(page_bytes))), flush=True)
        storage = Storage(str(pool_id), int(size), page_bytes)
        tensors = self.operations.create_kv_tensors(
            storage.reservation_bytes, 1, str(self.device), 1, 1,
            pool_id, True, page_bytes)
        if len(tensors) != 1:
            raise RuntimeError("Raw storage factory must return exactly one byte tensor")
        self.raw[storage.key] = tensors[0][:storage.size_bytes]
        self.residency.register(storage, pool_id)
        if not self.lazy:
            self.ensure(self.residency.full())
        return self.raw[storage.key]

    def find_storage(self, tensor):
        address = tensor.untyped_storage().data_ptr()
        for key, raw in self.raw.items():
            if address == raw.untyped_storage().data_ptr():
                return key, tensor.data_ptr() - raw.data_ptr()
        raise ValueError("Native KV view is not backed by the captured elastic allocation")

    def layout(self, config, views):
        spans = []
        for group_id, group in enumerate(config.kv_cache_groups):
            for name in group.layer_names:
                if name not in views:
                    raise ValueError(f"Native cache view missing for {name}")
                parts = views[name]
                if isinstance(parts, torch.Tensor):
                    parts = (parts,)
                if not isinstance(parts, (tuple, list)) or not parts:
                    raise ValueError("Native cache must expose explicit tensor components")
                for tensor in parts:
                    if not isinstance(tensor, torch.Tensor):
                        raise ValueError("Unknown native cache component contract")
                    key, offset = self.find_storage(tensor)
                    spans.extend(block_first_spans(
                        storage=key, group_id=group_id, offset=offset,
                        shape=tuple(tensor.shape), strides=tuple(tensor.stride()),
                        itemsize=tensor.element_size(), num_blocks=config.num_blocks))
        return Layout(self.residency.storages.values(), spans)


class NativeMetadataViews(TorchDispatchMode):
    """Reject data access while lazy native allocations are being reshaped.

    An unfamiliar native reshape must fail before a copy/convert kernel reads
    unbacked addresses. Tensor storage/layout validation follows these views.
    This list is an engine interface contract, never a model-name allowlist.
    """

    _metadata_ops = frozenset((
        'aten.view.default', 'aten.view.dtype', 'aten._unsafe_view.default',
        'aten.as_strided.default', 'aten.slice.Tensor', 'aten.select.int',
        'aten.transpose.int', 'aten.permute.default', 'aten.alias.default',
        'aten.detach.default', 'aten.squeeze.default', 'aten.squeeze.dim',
        'aten.squeeze.dims', 'aten.unsqueeze.default', 'aten.expand.default',
        'aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.unbind.int',
    ))

    def __init__(self, arena):
        super().__init__()
        self.arena = arena

    def _uses_native_storage(self, value):
        if isinstance(value, torch.Tensor):
            if value.device != self.arena.device:
                return False
            address = value.untyped_storage().data_ptr()
            return any(address == raw.untyped_storage().data_ptr()
                       for raw in self.arena.raw.values())
        if isinstance(value, dict):
            return any(self._uses_native_storage(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return any(self._uses_native_storage(item) for item in value)
        return False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (self.arena.lazy and str(func) not in self._metadata_ops
                and self._uses_native_storage((args, kwargs))):
            raise ValueError(f'Lazy native layout requires a metadata-only view; got {func}')
        return func(*args, **kwargs)


class NativeByteAllocation(NativeMetadataViews):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten.zeros.default:
            device = torch.device(kwargs.get('device') or 'cpu')
            if device.type == self.arena.device.type:
                shape = args[0]
                if (kwargs.get('dtype') != torch.int8 or len(shape) != 1
                        or device != self.arena.device):
                    raise ValueError("Native KV allocator changed its raw byte-buffer contract")
                return self.arena.allocate(shape[0])
        return super().__torch_dispatch__(func, types, args, kwargs)
