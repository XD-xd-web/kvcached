# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native vLLM scheduler with an explicit, versioned residency side channel."""

import json
import math
import os
import time

from vllm.v1.core.kv_cache_utils import get_group_id
from vllm.v1.core.sched.scheduler import Scheduler

from kvcached.integration.vllm import native_gate, native_value
from kvcached.integration.vllm.native_residency import NativeOwnershipEncoder, snapshot_ownership
from kvcached.integration.vllm.native_ownership_journal import NativeOwnershipJournal


class NativeResidencyScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._kvcached_epoch = 0
        self._page_locality = None
        page_locality = os.getenv('KVCACHED_NATIVE_PAGE_LOCALITY') == '1'
        reuse_mapped = os.getenv('KVCACHED_NATIVE_REUSE_MAPPED_UNDER_PRESSURE') == '1'
        if os.getenv('KVCACHED_NATIVE_PAGE_DENSITY') == '1' and not page_locality:
            raise ValueError('Page density requires physical-page locality')
        if reuse_mapped and not page_locality:
            raise ValueError('Mapped-page pressure reuse requires physical-page locality')
        allow_async = (
            os.getenv('KVCACHED_NATIVE_ALLOW_ASYNC_SCHEDULING', '0') == '1'
            and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1'
        )
        if page_locality and (os.getenv('KVCACHED_NATIVE_CAPACITY') == '1'
                              or os.getenv('KVCACHED_NATIVE_GATE') != '1'
                              or (self.vllm_config.scheduler_config.async_scheduling
                                  and not allow_async)
                              or self.vllm_config.parallel_config.data_parallel_size != 1):
            raise ValueError('Page locality requires a synchronous single-DP elastic native gate')
        self._reuse_mapped_enabled = reuse_mapped
        self._gate_headroom_bytes = None
        self._reuse_mapped_switch_ts = 0.0
        try:
            self._reuse_mapped_min_dwell_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_REUSE_MIN_DWELL_S', '2.0')))
        except ValueError:
            self._reuse_mapped_min_dwell_s = 2.0
        self._native_admission = None
        self._ownership_encoder = None
        journal_enabled = os.getenv('KVCACHED_NATIVE_OWNERSHIP_JOURNAL') == '1'
        if journal_enabled and os.getenv('KVCACHED_NATIVE_OWNERSHIP_DIFF') != '1':
            raise ValueError('Ownership journal requires ownership diff')
        if os.getenv('KVCACHED_NATIVE_OWNERSHIP_DIFF') == '1':
            if os.getenv('KVCACHED_NATIVE_CAPACITY') == '1':
                raise ValueError('Ownership diff requires elastic mode without capacity admission')
            if (journal_enabled
                    and self.vllm_config.scheduler_config.async_scheduling
                    and not allow_async):
                raise ValueError('Ownership journal requires synchronous scheduling')
        # Optional budget-derived running limit: vLLM fixes max_num_seqs at
        # boot, which is a poor proxy for KV usage (six 49k-token requests need
        # 21 GiB). The limit below is recomputed from live free memory so the
        # room a sleeping peer needs for its wake is never committed.
        self._configured_max_num_seqs = getattr(
            self, 'max_num_running_reqs', None)
        self._dynamic_seqs = os.getenv('KVCACHED_NATIVE_DYNAMIC_SEQS') == '1'
        if self._dynamic_seqs:
            try:
                self._wake_reserve_bytes = int(os.getenv(
                    'KVCACHED_NATIVE_WAKE_RESERVE_BYTES', str(39 << 30)))
                self._seq_kv_bytes = max(1, int(os.getenv(
                    'KVCACHED_NATIVE_SEQ_KV_BYTES', str(1536 << 20))))
                self._budget_margin_bytes = int(os.getenv(
                    'KVCACHED_NATIVE_BUDGET_MARGIN_BYTES', str(2 << 30)))
            except ValueError:
                self._dynamic_seqs = False
            self._dynamic_seq_logged = None
        self._sleep_burst = (
            os.getenv('KVCACHED_NATIVE_SLEEP_BURST', '0') == '1'
            and self._dynamic_seqs)
        self._shrink_preempted_this_step = False
        self._shrink_needs_preempt_gen = None
        self._shrink_preempt_tried_gen = None
        self._shrink_preempt_gen = None
        self._shrink_preempt_rounds = 0
        # Gate retirement runs in the worker processes. When those are the same
        # process (in-process TP1 executor) the scheduler calls the arena
        # directly; otherwise it asks every rank once per idle/pressure point.
        self._gate_rpc = None
        self._gate_pressure = False
        self._gate_peer_release = False
        self._gate_total_bytes = 0
        self._gate_non_kv_bytes = 0
        self._gate_mapped_bytes = 0
        self._gate_active_physical_bytes = None
        self._gate_free_bytes = None
        self._gate_telemetry_probed = False
        self._gate_telemetry_ts = 0.0
        self._valve_probe_attempt_ts = 0.0
        self._valve_refreshes = self._valve_refresh_failures = 0
        try:
            self._valve_poll_s = float(os.getenv('KVCACHED_NATIVE_VALVE_POLL_S', '0.25'))
            if not math.isfinite(self._valve_poll_s) or self._valve_poll_s < 0:
                self._valve_poll_s = 0.25
        except ValueError:
            self._valve_poll_s = 0.25
        self._gate_last_probe_ts = 0.0
        self._last_step_was_idle = True
        try:
            self._gate_new_req_probe_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_GATE_NEW_REQ_PROBE_S', '0.5')))
        except ValueError:
            self._gate_new_req_probe_s = 0.5
        self._active_zone_cutoff = 0
        self._active_zone_page_blocks = 16
        try:
            zone_ratio = float(os.getenv(
                'KVCACHED_NATIVE_ACTIVE_ZONE_RATIO', '0'))
            page_blocks = max(1, int(os.getenv(
                'KVCACHED_NATIVE_PAGE_BLOCKS', '16')))
        except ValueError:
            zone_ratio, page_blocks = 0.0, 16
        if 0.0 < zone_ratio < 1.0:
            try:
                pool = self.kv_cache_manager.coordinator.block_pool
                total_blocks = int(getattr(pool, 'num_gpu_blocks', 0) or 0)
                if total_blocks > 0:
                    raw_cutoff = int(total_blocks * zone_ratio)
                    aligned = (raw_cutoff // page_blocks) * page_blocks
                    cutoff = aligned if aligned >= page_blocks else raw_cutoff
                    if 0 < cutoff < total_blocks:
                        if page_locality:
                            self._active_zone_cutoff = cutoff
                            self._active_zone_page_blocks = page_blocks
                        else:
                            self._install_active_zone_allocator(
                                pool, cutoff, page_blocks)
            except Exception:  # noqa: BLE001
                pass
        # Optional value-density eviction: cached blocks are ordered by how
        # long ago they were last useful instead of by queue position.
        self._prefix_value = (native_value.PrefixReuseTracker()
                              if native_value.enabled() else None)
        # A host-backed prefix comes back as one atomic mapping. When the device
        # cannot fit that burst (the peer is awake), recomputing the prefix is
        # slower but never fatal, so the lookup below refuses the hit instead
        # of handing the worker a step it cannot back.
        self._restore_gate = (os.getenv('KVCACHED_NATIVE_RESTORE_GATE', '1')
                              != '0'
                              and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1')
        try:
            self._restore_reserve = max(0, int(os.getenv(
                'KVCACHED_NATIVE_RESTORE_RESERVE_BYTES', str(1 << 30))))
            self._relief_free_bytes = max(0, int(os.getenv(
                'KVCACHED_NATIVE_RELIEF_FREE_BYTES', str(6 << 30))))
            self._relief_blocks = max(1, int(os.getenv(
                'KVCACHED_NATIVE_RELIEF_BLOCKS', '32')))
            self._relief_interval_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_RELIEF_INTERVAL_S', '2')))
        except ValueError:
            self._restore_gate = False
        self._restore_credit = None
        self._restore_skipped = 0
        self._restore_skipped_bytes = 0
        self._restore_rejected_total = 0
        self._restore_rejected_bytes_total = 0
        self._restore_deferred_total = 0
        self._step_restore_rejected = False
        self._restore_failed = 0
        self._restore_deferred = 0
        self._relief_last = 0.0
        self._tp_host_backed = {}
        self._tp_host_offload = (
            os.getenv('KVCACHED_NATIVE_ASYNC_HOST_OFFLOAD') == '1')
        self._tp_l2_enabled = os.getenv('KVCACHED_NATIVE_HOST_L2') == '1'
        self._tp_l2_hashes = set()
        self._tp_l2_inflight = {}  # src_bid -> sent_hash
        self._pending_l2_restores = {}  # dst_bid -> (key, group_id, dst_bid)
        self._tp_l2_stats = dict(
            mirror_calls=0, queued=0, hits=0, restored_blocks=0,
            restored_bytes=0, discarded_untouched=0, failed=0,
            cancelled_inflight=0, host_bytes=0,
        )
        self._semantic_finished_blocks = set()
        self._semantic_ttl_pins = {}
        self._semantic_marked_reqs = {}
        self._admit_hot_streak = 0
        self._waiting_head_is_hot_bypass = False
        self._waiting_hot_req_ids = set()
        if self._prefix_value is not None or self._restore_gate or self._tp_l2_enabled:
            pool = self.kv_cache_manager.coordinator.block_pool
            original = pool.get_cached_block
            tracker = self._prefix_value

            def tracked_cached_block(block_hash, kv_cache_group_ids,
                                     _original=original, _tracker=tracker):
                blocks = _original(block_hash, kv_cache_group_ids)
                if getattr(self, '_probing_waiting_hit', False):
                    return blocks
                if (blocks is None
                        and getattr(self, '_tp_l2_enabled', False)
                        and getattr(self, '_tp_l2_hashes', None)):
                    blocks = self._materialize_l2_hit(
                        block_hash, kv_cache_group_ids)
                if self._restore_gate and blocks:
                    blocks = self._admit_restore(blocks, block_hash=block_hash)
                if _tracker is not None and blocks:
                    native_value.note_hits(_tracker, blocks)
                return blocks

            pool.get_cached_block = tracked_cached_block
        if self._restore_gate and hasattr(self.kv_cache_manager, 'allocate_slots'):
            orig_allocate = self.kv_cache_manager.allocate_slots

            def _guarded_allocate_slots(request, *args, _orig=orig_allocate, **kwargs):
                new_blocks = _orig(request, *args, **kwargs)
                if (new_blocks is None
                        or not getattr(self, '_step_restore_rejected', False)
                        or not native_gate.installed()):
                    return new_blocks
                block_ids = self._extract_block_ids(new_blocks)
                if block_ids and not native_gate.ensure_blocks(block_ids):
                    if getattr(request, 'num_computed_tokens', 0) == 0:
                        self.kv_cache_manager.free(request)
                    self._restore_deferred += 1
                    self._restore_deferred_total += 1
                    return None
                return new_blocks

            self.kv_cache_manager.allocate_slots = _guarded_allocate_slots
        try:
            # Busy-mode probe period in scheduling epochs. It must not depend
            # on the previous sample, or pressure that rises mid-decode is
            # never re-examined until the next empty step.
            self._gate_probe_epochs = max(1, int(os.getenv(
                'KVCACHED_NATIVE_GATE_PROBE_EPOCHS', '16')))
        except ValueError:
            self._gate_probe_epochs = 16
        if (os.getenv('KVCACHED_NATIVE_GATE') == '1'
                and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1'):
            from kvcached.integration.vllm.native_executor import executor_for
            try:
                executor = executor_for(self.vllm_config)
            except ValueError:
                executor = None
            if executor is not None and not getattr(executor, 'in_process', False):
                self._gate_rpc = executor.collective_rpc
            elif executor is None and self.vllm_config.parallel_config.world_size > 1:
                # Without a native executor the scheduler cannot reach the
                # worker arenas, and the gate would silently stop retiring.
                raise ValueError(
                    "KVCACHED_NATIVE_GATE with TP>1 requires the native capacity executor")
        if page_locality:
            rows = (self._gate_rpc('kvcached_native_layout') if self._gate_rpc
                    else [native_gate.layout_description()])
            self._install_page_locality(rows)
        if os.getenv('KVCACHED_NATIVE_CAPACITY') == '1':
            from kvcached.native_capacity import NativeBudget
            from kvcached.integration.vllm.native_admission import NativeAdmission
            from kvcached.integration.vllm.native_executor import executor_for

            executor = executor_for(self.vllm_config)
            limit = os.getenv('KVCACHED_NATIVE_LIMIT_BYTES')
            prefix = os.getenv('KVCACHED_NATIVE_PREFIX_BLOCKS')
            budget = NativeBudget(0, None if limit is None else int(limit),
                                  None if prefix is None else int(prefix))
            self._native_admission = NativeAdmission(
                self.kv_cache_manager, get_group_id, executor.collective_rpc,
                range(executor.world_size), budget,
                in_process=getattr(executor, 'in_process', False))
            executor.native_admission = self._native_admission
            self._native_admission.reconcile()

        # Locality and other pool policies install their method wrappers first.
        # The journal must observe the final mutation API, including cache reset.
        if os.getenv('KVCACHED_NATIVE_OWNERSHIP_DIFF') == '1':
            journal = (NativeOwnershipJournal(self.kv_cache_manager.coordinator)
                       if journal_enabled else None)
            self._ownership_encoder = NativeOwnershipEncoder(
                journal=journal,
                verify=os.getenv('KVCACHED_NATIVE_OWNERSHIP_VERIFY') == '1')

    def _install_page_locality(self, rows):
        from kvcached.native_locality import PageGeometry, PageLocalityAllocator
        from kvcached.residency import Layout, Storage, BlockSpan

        world = self.vllm_config.parallel_config.world_size
        if (len(rows) != world or {r.get('rank') for r in rows} != set(range(world))
                or any(r.get('version') != 1 for r in rows)):
            raise ValueError('Missing or incompatible worker page geometry')
        layouts = [Layout([Storage(**s) for s in r['storages']],
                          [BlockSpan(**s) for s in r['spans']]) for r in rows]
        geometry = PageGeometry(layouts)
        self._page_locality = PageLocalityAllocator(
            self.kv_cache_manager.coordinator.block_pool, geometry,
            self._active_zone_cutoff,
            density=os.getenv('KVCACHED_NATIVE_PAGE_DENSITY') == '1').install()
        print('[kvcached-page-locality] ' + json.dumps(self._page_locality.status()), flush=True)

    def _logical_active_kv_bytes(self):
        """Logical active KV held by running requests (excluding free prefix cache)."""
        try:
            pool = self.kv_cache_manager.coordinator.block_pool
            total = int(getattr(pool, 'num_gpu_blocks', 0) or 0)
            free = int(pool.get_num_free_blocks())
            size = int(getattr(self.cache_config,
                               'kv_cache_memory_bytes', 0) or 0)
        except Exception:  # noqa: BLE001
            return None
        if total <= 0 or size <= 0:
            return None
        return max(0, total - free) * size // total

    def _active_kv_bytes(self):
        """Non-evictable KV, including shared-page physical amplification."""
        physical = (native_gate.active_physical_bytes()
                    if native_gate.installed() else
                    getattr(self, '_gate_active_physical_bytes', None))
        logical = self._logical_active_kv_bytes()
        if logical is None:
            return physical
        return max(logical, physical or 0)

    def _device_budget_inputs(self):
        """Return (total, non_kv, mapped, free) from local gate or TP RPC cache."""
        if native_gate.installed():
            try:
                import torch
                free, total = (int(v) for v in torch.npu.mem_get_info())
            except Exception:  # noqa: BLE001
                return None
            return (total, int(native_gate.non_kv_bytes()),
                    int(native_gate.mapped_bytes()), free)
        if self._gate_rpc is None:
            return None
        if getattr(self, '_gate_total_bytes', 0) <= 0 and not getattr(
                self, '_gate_telemetry_probed', False):
            self._gate_telemetry_probed = True
            self._gate_rows('status')
        total = int(getattr(self, '_gate_total_bytes', 0) or 0)
        if total <= 0:
            return None
        return (total,
                int(getattr(self, '_gate_non_kv_bytes', 0) or 0),
                int(getattr(self, '_gate_mapped_bytes', 0) or 0),
                getattr(self, '_gate_free_bytes', None))

    def _awake_budget_bytes(self):
        """Safe KV ceiling while the peer is awake."""
        inputs = self._device_budget_inputs()
        if inputs is None:
            return 0
        total, non_kv, _mapped, _free = inputs
        if not non_kv:
            return 0
        return (total - int(non_kv)
                - int(getattr(self, '_wake_reserve_bytes', 39 << 30))
                - int(getattr(self, '_budget_margin_bytes', 2 << 30)))

    def _uncapped_active_budget_bytes(self):
        """Physical active KV ceiling, expanding while peer sleeps."""
        awake = self._awake_budget_bytes()
        if not getattr(self, '_sleep_burst', False):
            return awake
        if self._reuse_mapped_blocked() is not None:
            return awake
        inputs = self._device_budget_inputs()
        if inputs is None:
            return awake
        _total, _non_kv, mapped, free = inputs
        if free is None:
            return awake
        margin = int(getattr(self, '_budget_margin_bytes', 2 << 30))
        live = max(0, int(free) + int(mapped) - margin)
        pool_size = int(getattr(
            getattr(self, 'cache_config', None), 'kv_cache_memory_bytes', 0) or 0)
        if pool_size > 0:
            live = min(live, pool_size)
        return max(awake, live) if awake > 0 else live

    def _burst_active_cap_bytes(self):
        """Configured logical active KV soft cap while sleep burst is active."""
        if not getattr(self, '_sleep_burst', False):
            return 0
        if self._reuse_mapped_blocked() is not None:
            return 0
        try:
            return max(0, int(os.getenv(
                'KVCACHED_NATIVE_BURST_ACTIVE_CAP_BYTES', '0')))
        except ValueError:
            return 0

    def _active_budget_bytes(self):
        """Active KV ceiling, expanding into borrowed peer room while peer sleeps."""
        live = self._uncapped_active_budget_bytes()
        # A soft cap on borrowed *active* KV deliberately leaves the rest of
        # the enlarged pool for warm multi-turn prefixes: matching stock
        # concurrency while keeping 18-19 GiB of prefix cache avoids both the
        # running starvation of the awake arm and the wake-time mass
        # preemption of an unbounded burst.
        cap = self._burst_active_cap_bytes()
        if cap > 0:
            live = min(max(1, live), cap)
        return live

    def _admit_valve_blocked(self, ratio):
        """Whether active KV hit either physical HBM ceiling or logical burst cap."""
        active = self._active_kv_bytes()
        uncapped = self._uncapped_active_budget_bytes()
        if active is not None and uncapped > 0 and active >= uncapped * ratio:
            return True
        cap = self._burst_active_cap_bytes()
        if cap > 0:
            logical = self._logical_active_kv_bytes()
            if logical is not None and logical >= cap:
                return True
        return False

    def _request_phys_freed(self, request):
        """Physical bytes a preemption would actually reclaim.

        Logical block counts overstate the release when blocks share pages.
        Returns None when page locality is unavailable so callers can fall
        back to computed-token ranking, and 0 when no page would be freed.
        """
        locality = getattr(self, '_page_locality', None)
        if locality is None:
            return None
        try:
            groups = self.kv_cache_manager.get_block_ids(request.request_id)
        except Exception:  # noqa: BLE001
            return None
        geometry = locality.geometry
        ids = {bid for group in groups for bid in group
               if 0 <= bid < len(geometry.block_pages)}
        if not ids:
            return 0
        pages = set()
        for bid in ids:
            pages.update(geometry.block_pages[bid])
        freed = 0
        for page in pages:
            own = sum(1 for bid in ids if page in geometry.block_pages[bid])
            if int(locality.active.get(page, 0)) - own <= 0:
                freed += geometry.weights[page]
        return freed

    def _preempt_for_shrink(self):
        """Preempt tail running requests when a waking peer needs room beyond awake ceiling."""
        self._shrink_preempted_this_step = False
        if not getattr(self, '_sleep_burst', False):
            return 0
        shrink_req = getattr(native_gate, 'shrink_request', None)
        shrink = shrink_req() if shrink_req is not None else None
        needs_gen = getattr(self, '_shrink_needs_preempt_gen', None)
        if shrink is None or needs_gen is None or needs_gen != shrink.get('generation'):
            return 0
        self._shrink_needs_preempt_gen = None
        running = getattr(self, 'running', None)
        if not running or len(running) <= 1:
            return 0
        active = self._active_kv_bytes()
        if active is None:
            return 0
        # Prefer the real mapped deficit over an unconditional awake * ratio:
        # the shrink request already encodes how many mapped bytes the waking
        # peer needs. A 1.25x safety factor covers unmap latency and shared
        # pages, which only release on the next ownership step.
        target_active = None
        if self._gate_rpc is not None and getattr(
                self, '_gate_active_physical_bytes', None) is not None:
            rows = self._gate_rows('status')
            active = self._active_kv_bytes()
            if rows:
                mapped_max, free_min = self._rank_mapped_and_free(rows)
                shrink_target = self._shrink_mapped_target(
                    shrink, mapped=mapped_max, free_now=free_min)
                if mapped_max > 0 and shrink_target > 0:
                    deficit = max(0, mapped_max - shrink_target)
                    if deficit <= 0:
                        return 0
                    target_active = max(
                        1, int(active - deficit * 1.25))
        if target_active is None:
            awake_ceiling = self._awake_budget_bytes()
            if awake_ceiling <= 0:
                return 0
            try:
                ratio = float(os.getenv(
                    'KVCACHED_NATIVE_ADMIT_VALVE_RATIO', '0.85'))
            except ValueError:
                ratio = 0.85
            target_active = int(awake_ceiling * ratio)
        if active <= target_active:
            return 0
        try:
            max_preempts = max(1, int(os.getenv(
                'KVCACHED_NATIVE_SHRINK_MAX_PREEMPTS', '16')))
        except ValueError:
            max_preempts = 16
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        total_blocks = int(getattr(pool, 'num_gpu_blocks', 0) or 0) if pool is not None else 0
        pool_bytes = int(getattr(
            getattr(self, 'cache_config', None), 'kv_cache_memory_bytes', 0) or 0)
        estimated_active = active
        preempted = 0
        while (len(running) > 1
               and estimated_active > target_active
               and preempted < max_preempts):
            # Prefer victims that actually release physical pages, ranked by
            # recompute cost per reclaimed byte. A request whose blocks share
            # pages with other active work releases nothing and would only
            # burn the preemption budget; fall back to computed tokens when
            # page locality is unavailable.
            scored = []
            for candidate in running:
                try:
                    if not self._request_blocks_can_be_freed(candidate):
                        continue
                except Exception:  # noqa: BLE001
                    continue
                computed = getattr(candidate, 'num_computed_tokens', 0)
                phys = self._request_phys_freed(candidate)
                if phys is not None:
                    if phys <= 0:
                        continue
                    scored.append((computed / max(1, phys), candidate, phys))
                else:
                    scored.append((computed, candidate, None))
            if not scored:
                break
            scored.sort(key=lambda item: item[0])
            _, victim, phys_freed = scored[0]
            try:
                before_free = int(pool.get_num_free_blocks()) if pool is not None else 0
                running.remove(victim)
                try:
                    self._preempt_request(
                        victim, time.time(),
                        drop_stale_output=getattr(self, 'requires_kv_delivery', False))
                except Exception as error:  # noqa: BLE001
                    running.append(victim)
                    print('KVCACHED_SHRINK_PREEMPT_FAILED ' + repr(error)[:120], flush=True)
                    break
                after_free = int(pool.get_num_free_blocks()) if pool is not None else 0
                if phys_freed:
                    freed_bytes = int(phys_freed)
                    estimated_active = max(0, estimated_active - freed_bytes)
                elif total_blocks > 0 and pool_bytes > 0:
                    freed_bytes = max(0, after_free - before_free) * pool_bytes // total_blocks
                    estimated_active = max(0, estimated_active - freed_bytes)
                preempted += 1
            except Exception as error:  # noqa: BLE001
                print('KVCACHED_SHRINK_PREEMPT_FAILED ' + repr(error)[:120], flush=True)
                break
        if preempted > 0:
            self._shrink_preempted_this_step = True
            print('KVCACHED_SHRINK_PREEMPT ' + json.dumps(dict(
                preempted=preempted, active_bytes=active,
                estimated_active_bytes=estimated_active,
                target_bytes=target_active, running_left=len(running),
                generation=shrink.get('generation'))), flush=True)
        return preempted

    def _preempt_over_water(self):
        """Preempt the lowest-priority request when active KV nears the line."""
        if os.getenv('KVCACHED_NATIVE_PREEMPT_OVERWATER', '0') != '1':
            return
        running = getattr(self, 'running', None)
        if not running:
            return
        active = self._active_kv_bytes()
        # The soft cap is an admission limit on the logical view, not the
        # physical safety line: shared pages routinely push physical usage
        # above it. Preempting at the capped line turns every amplified burst
        # into a per-step preemption loop, so guard the real HBM ceiling.
        ceiling = self._uncapped_active_budget_bytes()
        if active is None or ceiling <= 0:
            return
        try:
            ratio = float(os.getenv('KVCACHED_NATIVE_PREEMPT_RATIO', '0.95'))
        except ValueError:
            ratio = 0.95
        if active <= ceiling * ratio:
            return
        if self._gate_rpc is not None and getattr(
                self, '_gate_active_physical_bytes', None) is not None:
            # A completed/preempted request may have released shared pages
            # since the periodic sample. Recheck before choosing a victim.
            self._gate_rows('status')
            active = self._active_kv_bytes()
            if active is None or active <= ceiling * ratio:
                return
        victim = running[-1]
        try:
            if not self._request_blocks_can_be_freed(victim):
                return
            running.pop()
            self._preempt_request(
                victim, time.time(),
                drop_stale_output=getattr(self, 'requires_kv_delivery', False))
            print('KVCACHED_PREEMPT ' + json.dumps(dict(
                active_bytes=active, ceiling_bytes=ceiling,
                request=str(victim.request_id)[:24])), flush=True)
        except Exception as error:  # noqa: BLE001
            running.append(victim)
            print('KVCACHED_PREEMPT_FAILED ' + repr(error)[:120], flush=True)

    def _apply_dynamic_seq_limit(self):
        """Admit by KV budget instead of a fixed sequence count.

        free + mapped is the memory left after retiring every resident KV
        page; the wake reserve and a margin come out of it, and the remainder
        is how much *active* KV the engine may hold. Anything beyond that waits
        in the scheduler's queue without holding KV, so a sleeping peer can
        always map its weights.
        """
        self._refresh_blocked_valve()
        inputs = self._device_budget_inputs()
        if inputs is None:
            return
        total, non_kv, mapped, free = inputs
        if non_kv:
            # Whole-device ceiling: weights/workspaces plus the room a peer
            # needs to restore its weights, independent of who is resident now
            # (a wake can arrive at any media event).
            budget = (total - int(non_kv) - self._wake_reserve_bytes
                      - self._budget_margin_bytes)
        elif free is not None:
            # Startup fallback before the worker publishes its footprint:
            # free + mapped assumes the peer's weights are the reserve.
            budget = (int(free) + mapped - self._wake_reserve_bytes
                      - self._budget_margin_bytes)
        else:
            return
        # The static awake budget must not cap admission when the dynamic
        # ceiling (e.g. sleep burst) is larger; otherwise a configured
        # ADMIT_CAP would silently fail to expand.
        active_budget = self._active_budget_bytes()
        if active_budget > 0:
            budget = active_budget
        limit = max(1, int(budget // self._seq_kv_bytes))
        limit = min(limit, self._configured_max_num_seqs)
        # Admission valve on *active* KV only: blocks held by running
        # requests. Cached prefix blocks sit in the free queue and never
        # count, so a 32 GiB prefix cache cannot close the valve by itself.
        # The ceiling is the VLM-awake safe budget (~19 GB), not the larger
        # VLM-asleep ledger, so a wake can always be accommodated.
        if os.getenv('KVCACHED_NATIVE_ADMIT_VALVE', '0') == '1':
            try:
                ratio = float(os.getenv(
                    'KVCACHED_NATIVE_ADMIT_VALVE_RATIO', '0.85'))
                wide = int(os.getenv('KVCACHED_NATIVE_ADMIT_CAP', '0'))
            except ValueError:
                ratio, wide = 0.85, 0
            if wide > 0:
                limit = min(wide, self._configured_max_num_seqs)
            if getattr(self, '_shrink_preempted_this_step', False):
                limit = min(limit, max(1, len(getattr(self, 'running', ()))))
            elif self._admit_valve_blocked(ratio):
                running_n = len(getattr(self, 'running', ()))
                if (self._hot_admit_enabled()
                        and getattr(self, '_waiting_head_is_hot_bypass', False)):
                    limit = min(limit, max(1, running_n + 1))
                else:
                    limit = min(limit, max(1, running_n))
        headroom = getattr(self, '_gate_headroom_bytes', None)
        effective_floor = self._effective_shared_floor_bytes()
        if (headroom is not None and effective_floor > 0
                and headroom < effective_floor):
            limit = min(limit, max(1, len(getattr(self, 'running', ()))))
        # vLLM keeps two caps: max_num_running_reqs is the model-runner slot
        # count and must stay >= the live running set (the scheduler asserts it
        # every step), while max_num_active_reqs gates admission of new
        # requests. A shrinking budget may only stop new admissions.
        self.max_num_running_reqs = self._configured_max_num_seqs
        if limit != getattr(self, '_dynamic_active_limit', None):
            self._dynamic_active_limit = limit
            self.max_num_active_reqs = limit
            if self._dynamic_seq_logged != limit:
                self._dynamic_seq_logged = limit
                locality = getattr(self, '_page_locality', None)
                tiers = getattr(locality, 'tier_allocations', None)
                print('KVCACHED_DYNAMIC_SEQS ' + json.dumps(dict(
                    limit=limit, budget_bytes=budget, free_bytes=free,
                    mapped_bytes=mapped, non_kv_bytes=non_kv,
                    active_bytes=self._active_kv_bytes(),
                    logical_active_bytes=self._logical_active_kv_bytes(),
                    active_physical_bytes=getattr(
                        self, '_gate_active_physical_bytes', None),
                    active_ceiling_bytes=self._active_budget_bytes(),
                    ledger_headroom_bytes=getattr(
                        self, '_gate_headroom_bytes', None),
                    reuse_mapped=(getattr(locality, 'reuse_mapped', None)
                                  if locality is not None else None),
                    tier_allocations=(list(tiers)
                                      if tiers is not None else None),
                    valve_refreshes=getattr(self, '_valve_refreshes', 0),
                    valve_refresh_failures=getattr(self, '_valve_refresh_failures', 0),
                    margin_bytes=getattr(self, '_budget_margin_bytes', 2 << 30),
                    reserve=self._wake_reserve_bytes)), flush=True)

    def _complete_gate_telemetry(self, rows):
        """Only a complete, successful TP sample may relax an admission limit."""
        config = getattr(getattr(self, 'vllm_config', None), 'parallel_config', None)
        world = getattr(config, 'world_size', 0)
        if (type(world) is not int or world <= 0 or len(rows) != world
                or any(not isinstance(row, dict) for row in rows)):
            return False
        if (any(type(row.get('rank')) is not int for row in rows)
                or {row['rank'] for row in rows} != set(range(world))):
            return False
        fields = ('total_bytes', 'non_kv_bytes', 'mapped_bytes',
                  'active_physical_bytes', 'free_bytes')
        return all(row.get('ok') is True
                   and all(type(row.get(key)) is int and row[key] >= 0 for key in fields)
                   and row['total_bytes'] > 0 and row['non_kv_bytes'] > 0
                   for row in rows)

    def _refresh_blocked_valve(self):
        """Recheck queued work without waiting for the epoch-based heartbeat.

        This status RPC neither fences nor retires. Scheduler placement hints
        cannot reopen the valve: workers also retain pins and execution owners.
        Poll only while the cached physical sample would block waiting work.
        """
        if (self._gate_rpc is None or not getattr(self, 'waiting', ())
                or os.getenv('KVCACHED_NATIVE_ADMIT_VALVE', '0') != '1'
                or getattr(self, '_gate_active_physical_bytes', None) is None):
            return
        try:
            ratio = float(os.getenv('KVCACHED_NATIVE_ADMIT_VALVE_RATIO', '0.85'))
        except ValueError:
            ratio = 0.85
        if not self._admit_valve_blocked(ratio):
            return
        now = time.monotonic()
        latest = max(getattr(self, '_gate_telemetry_ts', 0.0) or 0.0,
                     getattr(self, '_valve_probe_attempt_ts', 0.0) or 0.0)
        if now - latest < getattr(self, '_valve_poll_s', 0.25):
            return
        fields = ('_gate_total_bytes', '_gate_non_kv_bytes', '_gate_mapped_bytes',
                  '_gate_active_physical_bytes', '_gate_free_bytes', '_gate_telemetry_ts')
        before = {key: getattr(self, key, None) for key in fields}
        shm_rows = self._try_read_shm_status()
        if shm_rows is not None:
            self._valve_probe_attempt_ts = time.monotonic()
            self._valve_refreshes = getattr(self, '_valve_refreshes', 0) + 1
            return
        rows = self._gate_rows('status')
        self._valve_probe_attempt_ts = time.monotonic()
        if not self._complete_gate_telemetry(rows):
            for key, value in before.items():
                setattr(self, key, value)
            self._valve_refresh_failures = getattr(self, '_valve_refresh_failures', 0) + 1
            return
        self._valve_refreshes = getattr(self, '_valve_refreshes', 0) + 1

    def schedule(self, *args, **kwargs):
        _sched_t0 = time.perf_counter()
        self._shrink_preempted_this_step = False
        self._reorder_waiting_for_hot_admit()
        if getattr(self, '_dynamic_seqs', False):
            self._preempt_for_shrink()
            if not self._shrink_preempted_this_step:
                self._preempt_over_water()
            self._apply_dynamic_seq_limit()
        if (getattr(self, '_restore_gate', False)
                and self._native_admission is None):
            self._restore_credit = None
            self._restore_skipped = 0
            self._restore_skipped_bytes = 0
            self._step_restore_rejected = False
            self._restore_failed = 0
            self._restore_deferred = 0
            self._relieve_before_restore()
        admission = self._native_admission
        denied_before = admission.denied_allocations if admission is not None else 0
        if admission is not None:
            admission.begin_step(self._kvcached_epoch + 1)
        try:
            output = super().schedule(*args, **kwargs)
        finally:
            if admission is not None:
                admission.end_schedule()
        self._update_hot_admit_streak(output)
        if admission is not None:
            # Predicted map-only work for the next step runs on the admission's
            # prefetch thread while this step executes; it never blocks here.
            admission.pipeline_prepare()
        if admission is None:
            idle = not output.total_num_scheduled_tokens
            if self._gate_rpc is not None:
                # Multi-process ranks. Answer any pending controller shrink
                # immediately so the sleeping peer is never starved; otherwise
                # retire unowned pages on idle steps or probe pressure.
                shrink = native_gate.shrink_request()
                if shrink is not None:
                    if not getattr(self, '_shrink_preempted_this_step', False):
                        self._apply_shrink_rpc(shrink)
                elif idle:
                    owns_prefix = self._connector_owns_prefix_cache()
                    if not owns_prefix:
                        self._gate_idle()
                    if self._gate_peer_release:
                        self._relieve_peer_rpc()
                    elif (not owns_prefix and self._gate_pressure
                          and self._should_maintain_pressure()):
                        # Evict only enough cold prefixes to cover the reserve
                        # deficit after idle retirement ran.
                        limit = self._deficit_evict_limit(
                            getattr(self, '_gate_headroom_bytes', None),
                            self._maintenance_reserve_bytes(),
                            fallback_none=True)
                        self._release_cold_prefix(limit=limit)
                    elif self._async_host_offload_enabled():
                        self._async_mirror_warm_prefixes()
                    elif self._host_l2_enabled():
                        self._l2_mirror_warm_prefixes()
                else:
                    emergency = bool(getattr(
                        self, '_emergency_maintain_pending', False))
                    headroom = getattr(self, '_gate_headroom_bytes', None)
                    effective_floor = self._effective_shared_floor_bytes()
                    floor_breached = (headroom is not None
                                      and effective_floor > 0
                                      and headroom < effective_floor)
                    block_bytes = self._pool_block_bytes()
                    new_blocks = (getattr(
                        output, 'new_block_ids_to_zero', None) or ())
                    inflight_mult = 2 if getattr(
                        getattr(getattr(self, 'vllm_config', None),
                                'scheduler_config', None),
                        'async_scheduling', False) else 1
                    step_exceeds_headroom = (
                        headroom is not None and block_bytes > 0
                        and inflight_mult * len(new_blocks) * block_bytes > headroom)
                    if emergency or floor_breached or step_exceeds_headroom:
                        self._emergency_maintain_pending = False
                        self._gate_status()
                        if self._gate_peer_release:
                            self._relieve_peer_rpc()
                        elif (not self._connector_owns_prefix_cache()
                              and (emergency
                                   or self._should_maintain_pressure())):
                            self._maintain_pressure_rpc()
                            if emergency:
                                print('KVCACHED_NATIVE_EMERGENCY_MAINTENANCE '
                                      + json.dumps(dict(
                                          headroom_bytes=getattr(
                                              self, '_gate_headroom_bytes', None),
                                          reserve_bytes=self._maintenance_reserve_bytes())),
                                      flush=True)
                    elif (self._kvcached_epoch % self._gate_probe_epochs == 0
                          or (getattr(output, 'scheduled_new_reqs', ())
                              and (getattr(self, '_last_step_was_idle', True)
                                   or time.monotonic() - getattr(self, '_gate_last_probe_ts', 0.0)
                                   >= getattr(self, '_gate_new_req_probe_s', 0.5)))):
                        self._gate_status()
                        if self._gate_peer_release:
                            self._relieve_peer_rpc()
                        elif (not self._connector_owns_prefix_cache()
                              and self._gate_pressure
                              and self._should_maintain_pressure()):
                            self._maintain_pressure_rpc()
                    self._maybe_mirror_on_busy(
                        emergency or floor_breached or step_exceeds_headroom)
            elif native_gate.installed():
                # The controller may ask this engine to release down to a byte
                # target before waking the sleeping peer: evict enough cold
                # prefixes and retire their pages at this step.
                shrink = native_gate.shrink_request()
                peer = shrink is not None or native_gate.peer_release_pending()
                limit = (self._shrink_blocks(shrink)
                         if shrink is not None
                         else (self._handoff_evict() if peer else None))
                if idle:
                    if shrink is not None:
                        self._apply_shrink(shrink, limit)
                    else:
                        # Gated elastic mode maps only what a step requires, so
                        # retirement waits for an empty scheduling point where
                        # its fence costs nothing. Never evict on the
                        # assumption of pressure: retiring unowned pages may be
                        # enough, and each cold prefix eviction costs a
                        # recompute later.
                        owns_prefix = self._connector_owns_prefix_cache()
                        if not owns_prefix and (native_gate.pressure() or peer):
                            native_gate.reclaim_idle()
                        if not owns_prefix and (native_gate.pressure() or peer):
                            # Cold prefixes still own their pages here.
                            self._release_cold_prefix(limit=limit)
                elif shrink is not None:
                    # A busy engine still has to answer the handoff: the peer
                    # is about to wake and needs the pages. The scheduler runs
                    # between steps, so the transition's fence only waits for
                    # the previous step, and the eviction keeps running work
                    # intact.
                    self._apply_shrink(shrink, limit)
                elif (not self._connector_owns_prefix_cache()
                      and (peer or native_gate.pressure(0.9))):
                    # Near the wall with no idle point: evicting cold prefixes
                    # is fence-free, and the worker's rejection path reclaims.
                    self._release_cold_prefix(limit=limit)
            self._last_step_was_idle = idle
        if getattr(self, '_tp_host_backed', None):
            stale_ids, restore_hashes = self._poll_tp_host_backed()
            if stale_ids:
                self._bump_offload('dropped_stale', len(stale_ids))
                self._drop_tp_host_blocks(stale_ids)
            if restore_hashes:
                self._restore_tp_host_blocks(restore_hashes)
        if getattr(self, '_pending_l2_restores', None):
            self._flush_pending_l2_restores()
        if getattr(self, '_tp_l2_inflight', None):
            self._cancel_overwritten_l2_inflight()
        self._kvcached_epoch += 1
        # The pinned multiprocess executor pickles SchedulerOutput, including
        # this side channel. Workers reject a missing/stale side channel rather
        # than continuing with incomplete ownership after transport changes.
        offloaded = set(native_gate.offloaded_block_ids())
        tp_host_backed = set(getattr(self, '_tp_host_backed', ()))
        pending_l2 = set()
        pending_map = getattr(self, '_pending_l2_restores', None)
        if pending_map:
            pending_pool = getattr(getattr(getattr(
                self, 'kv_cache_manager', None), 'coordinator', None),
                'block_pool', None)
            pending_blocks = (getattr(pending_pool, 'blocks', ())
                              if pending_pool is not None else ())
            # Unrestored placeholders hold no physical pages until a request
            # touches them, so ownership must not demand their pages.
            pending_l2 = {
                bid for bid in pending_map
                if 0 <= bid < len(pending_blocks)
                and getattr(pending_blocks[bid], 'ref_cnt', 0) == 0}
        skip_prefix = offloaded | tp_host_backed | pending_l2
        hash_snapshot = {}
        if offloaded:
            pool = self.kv_cache_manager.coordinator.block_pool
            for block_id in offloaded:
                if 0 <= block_id < len(pool.blocks):
                    block_hash = getattr(pool.blocks[block_id], 'block_hash',
                                         None)
                    if block_hash is not None:
                        hash_snapshot[block_id] = block_hash
        encoder = getattr(self, '_ownership_encoder', None)
        read_owners = snapshot_ownership if encoder is None else encoder.snapshot
        output.kvcached_ownership = read_owners(
            self.kv_cache_manager.coordinator, output,
            epoch=self._kvcached_epoch, decode_group=get_group_id,
            hashes=hash_snapshot, skip_prefix=skip_prefix)
        if encoder is not None and self._kvcached_epoch % 256 == 0:
            print('KVCACHED_OWNERSHIP_DIFF ' + json.dumps(
                dict(ts=time.time(), **encoder.stats)), flush=True)
        if getattr(self, '_restore_skipped', 0) or getattr(self, '_restore_deferred', 0):
            print('KVCACHED_NATIVE_RESTORE_GATE ' + json.dumps(dict(
                skipped_prefixes=getattr(self, '_restore_skipped', 0),
                skipped_bytes=getattr(self, '_restore_skipped_bytes', 0),
                failed_restore=getattr(self, '_restore_failed', 0),
                deferred_reqs=getattr(self, '_restore_deferred', 0),
                total_rejected=getattr(self, '_restore_rejected_total', 0),
                total_rejected_bytes=getattr(self, '_restore_rejected_bytes_total', 0),
                total_deferred=getattr(self, '_restore_deferred_total', 0),
                room_bytes=getattr(self, '_restore_credit', None),
                gate_stats=native_gate.restore_stats())), flush=True)
        if (admission is not None and not output.total_num_scheduled_tokens
                and admission.denied_allocations > denied_before):
            # The engine still processes cancellation/control between steps.
            # Avoid a hot RPC loop while a peer occupies the remaining memory.
            time.sleep(0.01)
        self._schedule_calls = getattr(self, '_schedule_calls', 0) + 1
        self._schedule_s = getattr(self, '_schedule_s', 0.0) + (
            time.perf_counter() - _sched_t0)
        if self._schedule_calls % 2048 == 0:
            print('KVCACHED_SCHED_STATS ' + json.dumps(dict(
                calls=self._schedule_calls,
                sched_ms=round(self._schedule_s * 1000.0, 1),
                avg_sched_ms=round(
                    self._schedule_s * 1000.0 / self._schedule_calls, 3))),
                flush=True)
        return output

    def _update_gate_telemetry(self, rows):
        """Cache worst-case per-rank HBM telemetry for TP>1 admission checks."""
        if not rows:
            return
        # Configured TP schedulers reject partial rows; unconfigured callers
        # retain the legacy collector interface.
        config = getattr(getattr(self, 'vllm_config', None), 'parallel_config', None)
        if config is not None and not self._complete_gate_telemetry(rows):
            return
        totals = [int(r['total_bytes']) for r in rows if r.get('total_bytes')]
        if totals:
            self._gate_total_bytes = min(totals)
        non_kvs = [int(r['non_kv_bytes']) for r in rows if r.get('non_kv_bytes')]
        if non_kvs:
            self._gate_non_kv_bytes = max(non_kvs)
        self._gate_mapped_bytes = max(
            (int(r.get('mapped_bytes') or 0) for r in rows), default=0)
        physical = [int(r['active_physical_bytes']) for r in rows
                    if r.get('active_physical_bytes') is not None]
        if len(physical) == len(rows):
            self._gate_active_physical_bytes = max(physical)
        frees = [int(r['free_bytes']) for r in rows
                 if r.get('free_bytes') is not None]
        if frees:
            self._gate_free_bytes = min(frees)
        budgets = [int(r['budget_bytes']) for r in rows
                   if int(r.get('budget_bytes') or 0) > 0]
        self._gate_budget_bytes = (
            min(budgets) if rows and len(budgets) == len(rows) else None)
        headrooms = [int(r['budget_bytes']) - int(r['charged_bytes']) for r in rows
                     if int(r.get('budget_bytes') or 0) > 0 and r.get('charged_bytes') is not None]
        self._gate_headroom_bytes = min(headrooms) if len(headrooms) == len(rows) else None
        if self._complete_gate_telemetry(rows):
            self._gate_telemetry_ts = time.monotonic()
        self._sync_reuse_mapped_mode()

    def _shared_headroom_floor_bytes(self):
        try:
            return max(0, int(os.getenv(
                'KVCACHED_NATIVE_SHARED_HEADROOM_FLOOR_BYTES',
                str(512 << 20))))
        except ValueError:
            return 512 << 20

    def _effective_shared_floor_bytes(self):
        floor = self._shared_headroom_floor_bytes()
        budget = getattr(self, '_gate_budget_bytes', None)
        if budget is not None and budget > 0:
            return min(floor, budget // 4)
        return floor

    def _maintenance_reserve_bytes(self):
        try:
            reserve = max(0, int(os.getenv(
                'KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES', str(2 << 30))))
        except ValueError:
            reserve = 2 << 30
        # The native gate ledger is shared across co-resident engines, so a
        # single engine must never clamp the reserve below the peer-allocation
        # headroom floor.
        return max(reserve, self._shared_headroom_floor_bytes())

    def _pool_block_bytes(self):
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        total_blocks = int(getattr(pool, 'num_gpu_blocks', 0) or 0) if pool is not None else 0
        pool_bytes = int(getattr(
            getattr(self, 'cache_config', None), 'kv_cache_memory_bytes', 0) or 0)
        if total_blocks > 0 and pool_bytes > 0:
            return pool_bytes // total_blocks
        return 0

    def _deficit_evict_limit(self, headroom, reserve, *, fallback_none=False):
        if headroom is None:
            return None if fallback_none else self._handoff_evict()
        limit = self._handoff_evict()
        block_bytes = self._pool_block_bytes()
        if block_bytes > 0:
            deficit = max(0, reserve - headroom)
            limit = max(1, min(
                limit, (deficit + block_bytes - 1) // block_bytes))
        return limit

    def note_capacity_exhausted(self):
        """Request an immediate bounded maintenance pass before the next step."""
        self._emergency_maintain_pending = True

    def _reuse_mapped_blocked(self):
        if getattr(self, '_gate_peer_release', False):
            return 'peer_release'
        for name, reason in (('offloaded_block_ids', 'offloaded'),
                             ('shrink_hold', 'shrink_hold'),
                             ('wake_in_progress', 'wake_in_progress')):
            fn = getattr(native_gate, name, None)
            if fn is not None and fn():
                return reason
        shrink_req = getattr(native_gate, 'shrink_request', None)
        if shrink_req is not None and shrink_req() is not None:
            return 'shrink_request'
        return None

    def _sync_reuse_mapped_mode(self):
        locality = getattr(self, '_page_locality', None)
        if not getattr(self, '_reuse_mapped_enabled', False) or locality is None:
            return
        reason = self._reuse_mapped_blocked()
        if reason is not None:
            self._reuse_mapped_switch_ts = 0.0
            if locality.set_reuse_mapped(False):
                print('KVCACHED_PAGE_LOCALITY_REUSE_MAPPED ' + json.dumps(dict(
                    enabled=False, reason=reason)), flush=True)
            return
        headroom = getattr(self, '_gate_headroom_bytes', None)
        if headroom is None and native_gate.installed():
            state = native_gate.budget_state() or {}
            if int(state.get('budget_bytes') or 0) > 0 and state.get('charged_bytes') is not None:
                headroom = int(state['budget_bytes']) - int(state['charged_bytes'])
        if headroom is None:
            return
        now = time.monotonic()
        last_switch = getattr(self, '_reuse_mapped_switch_ts', 0.0)
        min_dwell = getattr(self, '_reuse_mapped_min_dwell_s', 2.0)
        if last_switch > 0.0 and (now - last_switch) < min_dwell:
            return
        reserve = self._maintenance_reserve_bytes()
        enter = reserve + (1 << 30)
        exit_ = reserve + (3 << 30)
        if not locality.reuse_mapped and headroom <= enter:
            if locality.set_reuse_mapped(True):
                self._reuse_mapped_switch_ts = now
                print('KVCACHED_PAGE_LOCALITY_REUSE_MAPPED ' + json.dumps(dict(
                    enabled=True, headroom_bytes=headroom,
                    enter_bytes=enter, exit_bytes=exit_)), flush=True)
        elif locality.reuse_mapped and headroom >= exit_:
            if locality.set_reuse_mapped(False):
                self._reuse_mapped_switch_ts = now
                print('KVCACHED_PAGE_LOCALITY_REUSE_MAPPED ' + json.dumps(dict(
                    enabled=False, headroom_bytes=headroom,
                    enter_bytes=enter, exit_bytes=exit_)), flush=True)

    def _should_maintain_pressure(self):
        # The worker's pressure flag is a coarse 0.8 * budget threshold; the
        # scheduler must not spend a collective maintenance RPC on idle steps
        # unless ledger headroom is actually below the (slack-clamped) reserve.
        headroom = getattr(self, '_gate_headroom_bytes', None)
        return headroom is None or headroom < self._maintenance_reserve_bytes()

    def _gate_rows(self, action, **extra):
        """One collective gate call; an unreachable rank is reported, not fatal."""
        payload = {'action': action, **extra}
        try:
            rows = self._gate_rpc('kvcached_native_gate', kwargs=payload)
        except Exception as error:
            print('KVCACHED_NATIVE_GATE_FAILED ' + repr(error)[:160], flush=True)
            return []
        result = [row for row in (rows or []) if isinstance(row, dict)]
        self._update_gate_telemetry(result)
        return result

    def _ensure_gate_shm(self):
        if os.getenv('KVCACHED_NATIVE_SHM_TELEMETRY') != '1':
            return None
        shm = getattr(self, '_gate_shm', None)
        if shm is not None:
            return shm
        from kvcached.integration.vllm.native_gate_shm import (
            GateTelemetryShm, default_shm_path)
        config = getattr(getattr(self, 'vllm_config', None), 'parallel_config', None)
        world = max(1, int(getattr(config, 'world_size', 1) or 1))
        role = os.getenv('KVCACHED_NATIVE_ROLE', '') or 'default'
        device_key = os.getenv('KVCACHED_NATIVE_DEVICE_KEY', '').strip()
        path = os.getenv('KVCACHED_NATIVE_SHM_PATH') or default_shm_path(
            role, world, device_key)
        try:
            shm = GateTelemetryShm(path, world)
        except Exception:  # noqa: BLE001
            return None
        self._gate_shm = shm
        return shm

    def _try_read_shm_status(self):
        shm = self._ensure_gate_shm()
        if shm is None:
            return None
        try:
            max_age = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_SHM_MAX_AGE_S', '2.0')))
        except ValueError:
            max_age = 2.0
        rows = shm.read_all(max_age_s=max_age)
        self._shm_debug_calls = getattr(self, '_shm_debug_calls', 0) + 1
        if self._shm_debug_calls <= 5:
            print('KVCACHED_SHM_READ ' + json.dumps(dict(
                call=self._shm_debug_calls, hit=bool(rows),
                epoch=int(getattr(self, '_kvcached_epoch', 0)))),
                flush=True)
        if not rows:
            return None
        self._shm_status_hits = getattr(self, '_shm_status_hits', 0) + 1
        if self._shm_status_hits % 1024 == 0:
            print('KVCACHED_SHM_STATUS ' + json.dumps(dict(
                hits=self._shm_status_hits,
                epoch=int(getattr(self, '_kvcached_epoch', 0)))),
                flush=True)
        self._update_gate_telemetry(rows)
        return rows

    def _connector_owns_prefix_cache(self):
        """Whether vLLM's KV connector, not native retirement, owns prefixes.

        The connector copies cached blocks after vLLM frees them; native idle
        retirement would unmap those source pages first and turn the D2H store
        into a device fault, so that path must stay out of the way.
        """
        return (os.getenv('KVCACHED_NATIVE_CONNECTOR_OWNS_PREFIX_CACHE', '0')
                == '1')

    def _async_host_offload_enabled(self):
        return (bool(getattr(self, '_tp_host_offload', False))
                and self._gate_rpc is not None)

    def _poll_tp_host_backed(self):
        backed = getattr(self, '_tp_host_backed', None)
        if not backed:
            return [], {}
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        blocks = getattr(pool, 'blocks', None) if pool is not None else None
        if not blocks:
            return [], {}
        stale_ids = []
        restore_hashes = {}
        for bid, expected_hash in list(backed.items()):
            if not (0 <= bid < len(blocks)):
                stale_ids.append(bid)
                continue
            block = blocks[bid]
            current_hash = getattr(block, 'block_hash', None)
            if current_hash != expected_hash:
                stale_ids.append(bid)
            elif getattr(block, 'ref_cnt', 0) > 0:
                restore_hashes[bid] = expected_hash
        return stale_ids, restore_hashes

    def _drop_tp_host_blocks(self, block_ids):
        ids = [int(bid) for bid in block_ids]
        if not ids:
            return
        backed = getattr(self, '_tp_host_backed', None)
        if backed is not None:
            for bid in ids:
                backed.pop(bid, None)
        if self._gate_rpc is not None and getattr(self, '_tp_host_offload', False):
            self._gate_rows('offload_drop', block_ids=ids)

    def _bump_offload(self, key, amount=1):
        stats = getattr(self, '_offload_stats', None)
        if stats is None:
            stats = self._offload_stats = {
                'mirror_calls': 0, 'queued': 0, 'dropped_stale': 0,
                'restore_attempted': 0, 'restore_ok': 0,
                'restore_failed': 0, 'host_bytes': 0}
        stats[key] = int(stats.get(key, 0)) + int(amount)
        return stats

    def _maybe_mirror_on_busy(self, blocked):
        """Enqueue warm-prefix mirroring from busy steps.

        Idle-step mirroring never fires under sustained load, which is exactly
        when the host tier is needed. Every mirror step, enqueue one batch of
        the freshest cached prefixes; skip steps that are already servicing a
        shrink, peer release or maintenance so the D2H enqueue never competes
        with pressure handling.
        """
        if blocked or getattr(self, '_gate_pressure', False):
            return 0
        offload_fn = getattr(self, '_async_host_offload_enabled', None)
        offload_on = bool(offload_fn()) if callable(offload_fn) else False
        l2_fn = getattr(self, '_host_l2_enabled', None)
        l2_on = bool(l2_fn()) if callable(l2_fn) else False
        if not offload_on and not l2_on:
            return 0
        self._offload_busy_step = getattr(self, '_offload_busy_step', 0) + 1
        default_every = ('64' if l2_on else '128')
        env_key = ('KVCACHED_NATIVE_HOST_L2_MIRROR_EPOCHS'
                   if l2_on
                   else 'KVCACHED_NATIVE_OFFLOAD_MIRROR_EVERY_STEPS')
        try:
            every = max(1, int(os.getenv(env_key, default_every)))
        except ValueError:
            every = int(default_every)
        if self._offload_busy_step % every:
            return 0
        if l2_on:
            try:
                queued = self._l2_mirror_warm_prefixes()
            except Exception as error:  # noqa: BLE001
                print('KVCACHED_NATIVE_HOST_L2_MIRROR_FAILED '
                      + repr(error)[:120], flush=True)
                return 0
            print('KVCACHED_HOST_L2_STATS ' + json.dumps(dict(
                self._tp_l2_stats, ready_hashes=len(self._tp_l2_hashes),
                step=self._offload_busy_step)), flush=True)
            return queued
        try:
            queued = self._async_mirror_warm_prefixes()
        except Exception as error:  # noqa: BLE001
            print('KVCACHED_NATIVE_OFFLOAD_MIRROR_FAILED '
                  + repr(error)[:120], flush=True)
            return 0
        stats = self._bump_offload('mirror_calls')
        self._bump_offload('queued', queued)
        stats['host_bytes'] = max(
            int(stats.get('host_bytes') or 0),
            int(getattr(self, '_offload_host_bytes', 0) or 0))
        print('KVCACHED_NATIVE_OFFLOAD_STATS ' + json.dumps(dict(
            stats, backed=len(self._tp_host_backed),
            step=self._offload_busy_step)), flush=True)
        return queued

    def _free_queue_nodes(self, pool):
        queue = getattr(pool, 'free_block_queue', None)
        if queue is None:
            return []
        head = getattr(queue, 'fake_free_list_head', None)
        tail = getattr(queue, 'fake_free_list_tail', None)
        if head is None or tail is None:
            return list(queue.get_all_free_blocks())
        nodes = []
        node = head.next_free_block
        while node is not None and node is not tail:
            nodes.append(node)
            node = node.next_free_block
        return nodes

    def _host_l2_enabled(self):
        return (bool(getattr(self, '_tp_l2_enabled', False))
                and self._gate_rpc is not None)

    @staticmethod
    def _make_l2_key(block_hash, group_id):
        try:
            from vllm.v1.core.kv_cache_utils import (
                make_block_hash_with_group_id)
            return make_block_hash_with_group_id(block_hash, int(group_id))
        except Exception:  # noqa: BLE001
            if isinstance(block_hash, (bytes, bytearray, str)):
                raw = (block_hash.encode() if isinstance(block_hash, str)
                       else bytes(block_hash))
                return raw + int(group_id).to_bytes(4, 'big', signed=False)
            return (int(group_id), block_hash)

    @staticmethod
    def _decode_l2_group_id(block_hash):
        try:
            return int(get_group_id(block_hash))
        except Exception:  # noqa: BLE001
            if isinstance(block_hash, (bytes, bytearray)) and len(block_hash) >= 4:
                return int.from_bytes(block_hash[-4:], 'big', signed=False)
            if (isinstance(block_hash, tuple) and block_hash
                    and isinstance(block_hash[0], int)):
                return int(block_hash[0])
            return 0

    @staticmethod
    def _evict_block_hash(pool, block):
        maybe_evict = getattr(pool, '_maybe_evict_cached_block', None)
        if callable(maybe_evict):
            maybe_evict(block)
            return
        remove_hashes = getattr(pool, '_remove_cached_block_hashes', None)
        if callable(remove_hashes):
            remove_hashes(block)
            return
        old_key = getattr(block, 'block_hash', None)
        block.block_hash = None
        hash_map = getattr(pool, 'cached_block_hash_to_block', None)
        if old_key is not None and hash_map is not None:
            pop_fn = getattr(hash_map, 'pop', None)
            if callable(pop_fn):
                pop_fn(old_key, block.block_id)

    @staticmethod
    def _insert_l2_block_hash(pool, key, block):
        insert_fn = getattr(pool, '_insert_block_hash', None)
        if callable(insert_fn):
            try:
                insert_fn(key, block, None)
            except TypeError:
                insert_fn(key, block)
            return
        block.block_hash = key
        hash_map = getattr(pool, 'cached_block_hash_to_block', None)
        if hash_map is not None:
            insert_map = getattr(hash_map, 'insert', None)
            if callable(insert_map):
                insert_map(key, block)

    def _materialize_l2_hit(self, block_hash, kv_cache_group_ids):
        if not kv_cache_group_ids:
            return None
        keys = [self._make_l2_key(block_hash, gid) for gid in kv_cache_group_ids]
        hashes = getattr(self, '_tp_l2_hashes', ())
        if not all(key in hashes for key in keys):
            return None
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        free_q = getattr(pool, 'free_block_queue', None) if pool is not None else None
        if free_q is None:
            return None
        try:
            min_free = max(0, int(os.getenv(
                'KVCACHED_NATIVE_HOST_L2_MIN_FREE_BLOCKS', '32')))
        except ValueError:
            min_free = 32
        try:
            max_per_step = max(1, int(os.getenv(
                'KVCACHED_NATIVE_HOST_L2_MAX_RESTORE_PER_STEP', '256')))
        except ValueError:
            max_per_step = 256
        needed = len(keys)
        if int(getattr(free_q, 'num_free_blocks', 0)) < needed + min_free:
            return None
        pending = getattr(self, '_pending_l2_restores', None)
        if pending is None:
            pending = self._pending_l2_restores = {}
        if len(pending) + needed > max_per_step:
            return None
        new_blocks = free_q.popleft_n(needed)
        if len(new_blocks) < needed:
            if new_blocks:
                free_q.append_n(new_blocks)
            return None
        aliases = getattr(pool, 'cached_block_hashes_by_block', None) or {}
        for gid, key, blk in zip(kv_cache_group_ids, keys, new_blocks):
            if (getattr(blk, 'block_hash', None) is not None
                    or aliases.get(blk.block_id)):
                self._evict_block_hash(pool, blk)
            self._insert_l2_block_hash(pool, key, blk)
            pending[blk.block_id] = (key, int(gid), blk.block_id)
        free_q.append_n(new_blocks)
        stats = getattr(self, '_tp_l2_stats', None)
        if stats is not None:
            stats['hits'] += needed
        return new_blocks

    def _flush_pending_l2_restores(self):
        """Restore placeholders that a scheduled request actually touched.

        Placeholders persist across steps: at C=96 most L2 hits belong to
        requests still in the waiting queue, and discarding them at the end of
        the step threw the hit away. A placeholder keeps its hash with no
        physical pages (see skip_prefix) until a request references it, and is
        dropped only when the pool reuses the block or the cap is exceeded.
        """
        pending = getattr(self, '_pending_l2_restores', None)
        if not pending:
            return
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        blocks = getattr(pool, 'blocks', ()) if pool is not None else ()
        if not blocks:
            pending.clear()
            return
        stats = getattr(self, '_tp_l2_stats', None)
        active_targets = []
        dropped = 0
        for dst_bid, (key, gid, _bid) in list(pending.items()):
            if not (0 <= dst_bid < len(blocks)):
                pending.pop(dst_bid, None)
                dropped += 1
                continue
            blk = blocks[dst_bid]
            if getattr(blk, 'block_hash', None) != key:
                pending.pop(dst_bid, None)
                dropped += 1
                continue
            if getattr(blk, 'ref_cnt', 0) > 0:
                active_targets.append((key, gid, dst_bid))
        if stats is not None and dropped:
            stats['discarded_untouched'] += dropped
        try:
            max_pending = max(1, int(os.getenv(
                'KVCACHED_NATIVE_HOST_L2_MAX_PENDING', '1024')))
        except ValueError:
            max_pending = 1024
        while len(pending) > max_pending:
            old_bid = next(iter(pending))
            key, _gid, _bid = pending.pop(old_bid)
            if 0 <= old_bid < len(blocks):
                blk = blocks[old_bid]
                if (getattr(blk, 'block_hash', None) == key
                        and getattr(blk, 'ref_cnt', 0) == 0):
                    self._evict_block_hash(pool, blk)
            if stats is not None:
                stats['discarded_untouched'] += 1
        if not active_targets or self._gate_rpc is None:
            return
        to_restore = list(active_targets)
        for attempt in range(2):
            rows = self._gate_rows('l2_restore', targets=to_restore)
            if not rows or not all(row.get('ok') for row in rows):
                bad_keys = {k for k, _gid, _dst in to_restore}
                self._tp_l2_hashes.difference_update(bad_keys)
                for _k, _g, bid in to_restore:
                    pending.pop(bid, None)
                if stats is not None:
                    stats['failed'] += len(bad_keys)
                return
            missing_keys = set()
            failed_keys = set()
            for row in rows:
                missing_keys.update(row.get('missing') or ())
                failed_keys.update((row.get('failed') or {}).keys())
            key_to_bids = {}
            for key, _gid, bid in to_restore:
                key_to_bids.setdefault(key, []).append(bid)
            restored_keys = set(key_to_bids) - missing_keys - failed_keys
            for key in restored_keys:
                for bid in key_to_bids[key]:
                    pending.pop(bid, None)
            for key in missing_keys | failed_keys:
                self._tp_l2_hashes.difference_update([key])
                for bid in key_to_bids.get(key, ()):
                    pending.pop(bid, None)
                    if 0 <= bid < len(blocks):
                        blk = blocks[bid]
                        if getattr(blk, 'block_hash', None) == key:
                            # No host copy remains: the placeholder hash would
                            # hand out uninitialized pages.
                            self._evict_block_hash(pool, blk)
            if stats is not None and restored_keys:
                stats['restored_blocks'] += sum(
                    len(key_to_bids[key]) for key in restored_keys)
                stats['restored_bytes'] += max(
                    int(row.get('restored_bytes') or 0) for row in rows)
            if stats is not None and (missing_keys or failed_keys):
                stats['failed'] += len(missing_keys | failed_keys)
            if not failed_keys or attempt == 1:
                return
            self._maintain_pressure_rpc()
            to_restore = [(k, g, d) for k, g, d in to_restore
                          if k in failed_keys]
            if not to_restore:
                return

    def _cancel_overwritten_l2_inflight(self):
        inflight = getattr(self, '_tp_l2_inflight', None)
        if not inflight:
            return
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        blocks = getattr(pool, 'blocks', ()) if pool is not None else ()
        changed = []
        for bid, sent_hash in list(inflight.items()):
            if not (0 <= bid < len(blocks)):
                inflight.pop(bid, None)
                continue
            blk = blocks[bid]
            if (getattr(blk, 'ref_cnt', 0) > 0
                    or getattr(blk, 'block_hash', None) != sent_hash):
                changed.append(bid)
                inflight.pop(bid, None)
        if changed and self._gate_rpc is not None:
            self._gate_rows('l2_cancel_inflight', block_ids=changed)
            stats = getattr(self, '_tp_l2_stats', None)
            if stats is not None:
                stats['cancelled_inflight'] += len(changed)

    def _l2_mirror_warm_prefixes(self, limit=64):
        if not self._host_l2_enabled():
            return 0
        try:
            limit = max(1, int(os.getenv(
                'KVCACHED_NATIVE_HOST_L2_MIRROR_BATCH', str(limit))))
        except ValueError:
            pass
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        if pool is None:
            return 0
        hashes = getattr(self, '_tp_l2_hashes', set())
        items = []
        sent_map = {}
        for node in reversed(self._free_queue_nodes(pool)):
            if len(items) >= limit:
                break
            bhash = getattr(node, 'block_hash', None)
            if (not getattr(node, 'is_null', False)
                    and getattr(node, 'ref_cnt', 0) == 0
                    and bhash is not None
                    and bhash not in hashes):
                gid = self._decode_l2_group_id(bhash)
                items.append((node.block_id, gid, bhash))
                sent_map[node.block_id] = bhash
        rows = self._gate_rows('l2_mirror', block_items=items)
        if not rows or not all(row.get('ok') for row in rows):
            return 0
        ready_sets = [set(row.get('ready_hashes') or ()) for row in rows]
        common = set(ready_sets[0])
        for s in ready_sets[1:]:
            common &= s
        self._tp_l2_hashes = common
        inflight = getattr(self, '_tp_l2_inflight', None)
        if inflight is None:
            inflight = self._tp_l2_inflight = {}
        for bid, sent_hash in sent_map.items():
            if sent_hash in common:
                inflight.pop(bid, None)
            else:
                inflight[bid] = sent_hash
        for bid in [k for k, h in inflight.items() if h in common]:
            inflight.pop(bid, None)
        queued = sum(int(row.get('queued') or 0) for row in rows)
        stats = getattr(self, '_tp_l2_stats', None)
        if stats is not None:
            stats['mirror_calls'] += 1
            stats['queued'] += queued
            stats['host_bytes'] = max(
                [int(row.get('host_bytes') or 0) for row in rows] or [0])
        return queued

    def _async_mirror_warm_prefixes(self, limit=32):
        if not self._async_host_offload_enabled():
            return 0
        try:
            limit = max(1, int(os.getenv(
                'KVCACHED_NATIVE_OFFLOAD_MIRROR_BATCH', str(limit))))
        except ValueError:
            pass
        pool = getattr(getattr(getattr(
            self, 'kv_cache_manager', None), 'coordinator', None), 'block_pool', None)
        if pool is None:
            return 0
        backed = self._tp_host_backed
        offloaded = set(native_gate.offloaded_block_ids())
        to_mirror = {}
        # Prefer freshest cached blocks (tail of the LRU free queue).
        for node in reversed(self._free_queue_nodes(pool)):
            if len(to_mirror) >= limit:
                break
            bhash = getattr(node, 'block_hash', None)
            if (not getattr(node, 'is_null', False)
                    and getattr(node, 'ref_cnt', 0) == 0
                    and bhash is not None
                    and node.block_id not in offloaded
                    and node.block_id not in backed):
                to_mirror[node.block_id] = bhash
        rows = self._gate_rows('offload_mirror', block_hashes=to_mirror)
        if not rows or not all(row.get('ok') for row in rows):
            return 0
        self._offload_host_bytes = max(
            [int(row.get('host_bytes') or 0) for row in rows] or [0])
        rank_maps = []
        for row in rows:
            pairs = row.get('mirrored_blocks') or ()
            rank_maps.append({int(bid): h for bid, h in pairs})
        if not rank_maps:
            return 0
        common = set(rank_maps[0])
        for mapping in rank_maps[1:]:
            common &= set(mapping)
        blocks = getattr(pool, 'blocks', ())
        synced = {}
        for bid in common:
            h = rank_maps[0][bid]
            if not all(m.get(bid) == h for m in rank_maps[1:]):
                continue
            if 0 <= bid < len(blocks):
                blk = blocks[bid]
                if (getattr(blk, 'ref_cnt', 0) == 0
                        and getattr(blk, 'block_hash', None) == h):
                    synced[bid] = h
        self._tp_host_backed = synced
        return sum(int(row.get('queued') or 0) for row in rows)

    def _restore_tp_host_blocks(self, block_hashes):
        if not block_hashes or self._gate_rpc is None:
            return set()
        self._bump_offload('restore_attempted', len(block_hashes))
        pending = dict(block_hashes)
        all_failed = set()
        for attempt in range(2):
            rows = self._gate_rows('offload_restore', block_hashes=pending)
            if not rows:
                all_failed.update(pending)
                break
            failed = set()
            stale = set()
            for row in rows:
                failed.update(int(k) for k in (row.get('failed_blocks') or {}))
                stale.update(int(k) for k in (row.get('stale_blocks') or ()))
            if stale:
                self._bump_offload('dropped_stale', len(stale))
            for bid in set(pending) - failed - stale:
                self._tp_host_backed.pop(bid, None)
            if stale:
                self._drop_tp_host_blocks(stale)
            if not failed or attempt == 1:
                all_failed = failed | stale
                if failed:
                    self._drop_tp_host_blocks(failed)
                break
            self._maintain_pressure_rpc()
            pending = {bid: pending[bid] for bid in failed if bid in pending}
        self._bump_offload('restore_ok',
                           len(block_hashes) - len(all_failed))
        if all_failed:
            self._bump_offload('restore_failed', len(all_failed))
            print('KVCACHED_TP_HOST_RESTORE_FAILED ' + json.dumps(dict(
                failed=sorted(all_failed))), flush=True)
        return all_failed

    def _gate_status(self):
        """Sample per-rank pressure only; never fences and never retires."""
        self._gate_last_probe_ts = time.monotonic()
        rows = self._try_read_shm_status()
        if rows is None:
            rows = self._gate_rows('status')
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)

    def _gate_idle(self):
        """Ask every rank to retire unowned pages if its ledger is tight."""
        self._gate_last_probe_ts = time.monotonic()
        rows = self._gate_rows('idle')
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)
        return sum(int(row.get('reclaimed') or 0) for row in rows)

    def _maintain_pressure_rpc(self):
        """Retire garbage before workers enter their blocking growth path.

        Ordinary passes preserve all prefix hashes. Near the shared ledger's
        limit, retire cold prefixes as well, at this serialized boundary, so
        two active engines do not both wait inside execute_model for a
        scheduler that can no longer service the peer's release request.
        Bounds limit synchronous work; they are not a capacity admission proof.
        """
        batch = max(1, int(os.getenv(
            'KVCACHED_NATIVE_MAINTENANCE_BYTES', str(128 << 20))))
        reserve = self._maintenance_reserve_bytes()
        rows = self._gate_rows('maintenance', limit_bytes=batch)
        evicted = []
        reclaimed = sum(int(row.get('reclaimed') or 0) for row in rows)
        for _ in range(4):
            if not rows or not all(row.get('ok') for row in rows):
                break
            budgets = [int(row.get('budget_bytes') or 0) for row in rows]
            if not all(budgets):
                break
            headroom = min(budget - int(row.get('charged_bytes') or 0)
                           for budget, row in zip(budgets, rows))
            if headroom >= reserve:
                break
            # Release garbage first. Only evict prefixes if no rank has any
            # physical progress left from the preceding bounded pass.
            if not any(int(row.get('reclaimed') or 0) for row in rows):
                # Evict only enough blocks to restore the reserve: a fixed
                # 64-block batch over-evicts warm prefixes by ~1 GiB per
                # maintenance pass.
                limit = self._deficit_evict_limit(headroom, reserve)
                extra = self._evict_cold_prefixes(limit)
                if not extra:
                    break
                evicted += extra
            rows = self._gate_rows('maintenance', block_ids=list(evicted),
                                   limit_bytes=max(batch, 512 << 20))
            reclaimed += sum(int(row.get('reclaimed') or 0) for row in rows)
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)
        if reclaimed or evicted:
            print('KVCACHED_NATIVE_MAINTENANCE ' + json.dumps(dict(
                reclaimed_bytes=reclaimed, blocks=len(evicted),
                ranks=len(rows))), flush=True)
        return reclaimed

    def _relieve_peer_rpc(self):
        """Make cold-prefix eviction visible as physical capacity on every rank."""
        self._sync_reuse_mapped_mode()
        evicted = []
        reclaimed_by_rank = {}
        progress = False
        for attempt in range(4):
            extra = self._evict_cold_prefixes(self._handoff_evict())
            evicted += extra
            rows = self._gate_rows('reclaim_excluding', block_ids=list(evicted))
            for index, row in enumerate(rows):
                rank = int(row.get('rank', index))
                reclaimed_by_rank[rank] = (reclaimed_by_rank.get(rank, 0)
                                           + int(row.get('reclaimed') or 0))
            progress = bool(rows) and all(
                reclaimed_by_rank[int(row.get('rank', index))] > 0
                for index, row in enumerate(rows))
            pending = any(row.get('peer_release_pending') for row in rows)
            if progress or not extra or not pending:
                break
        reclaimed = sum(reclaimed_by_rank.values())
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)
        print('KVCACHED_NATIVE_PEER_RELIEF ' + json.dumps(dict(
            blocks=len(evicted), tp_ranks=len(rows),
            eviction_rounds=attempt + 1, physical_progress=progress,
            reclaimed_bytes_by_rank=reclaimed_by_rank,
            reclaimed_bytes=reclaimed)), flush=True)
        return reclaimed

    def _handoff_evict(self):
        try:
            return max(1, int(os.getenv('KVCACHED_NATIVE_HANDOFF_EVICT', '64')))
        except ValueError:
            return 64

    def _shrink_mapped_target(self, shrink, *, mapped=None, free_now=None):
        """Mapped-bytes ceiling implied by a shrink request.

        A request may name the device-free bytes the peer needs instead of a
        mapped ceiling: the controller knows how much room the restore wants,
        not how this engine's pages are laid out. Releasing only the deficit
        keeps the host round trip proportional to the actual shortfall.
        """
        try:
            target = int(shrink.get('bytes') or 0)
        except (TypeError, ValueError):
            target = 0
        try:
            free_target = int(shrink.get('free_bytes') or 0)
        except (TypeError, ValueError):
            free_target = 0
        if free_target <= 0:
            return target
        if free_now is None:
            free_now = native_gate.device_free_bytes()
        if mapped is None:
            mapped = native_gate.mapped_bytes()
        if free_now is None:
            return target
        deficit = free_target - int(free_now)
        if deficit <= 0:
            return mapped
        return max(0, mapped - deficit)

    @staticmethod
    def _rank_mapped_and_free(rows):
        mapped_max = max(
            (int(r.get('mapped_bytes') or 0) for r in rows), default=0)
        frees = [int(r['free_bytes']) for r in rows
                 if r.get('free_bytes') is not None]
        free_min = min(frees) if frees else None
        return mapped_max, free_min

    def _apply_shrink_rpc(self, shrink):
        """TP>1 shrink: sample ranks, retire/evict if needed, ACK worst-case."""
        self._sync_reuse_mapped_mode()
        rows = self._gate_rows('status')
        if not rows:
            print('KVCACHED_NATIVE_SHRINK_FAILED ' + json.dumps(dict(
                reason='no-rank-rows',
                generation=shrink.get('generation'))), flush=True)
            return
        mapped_max, free_min = self._rank_mapped_and_free(rows)
        target = self._shrink_mapped_target(
            shrink, mapped=mapped_max, free_now=free_min)
        evicted = []
        reclaimed = 0
        eviction_rounds = 0
        observed_per_block = None
        if mapped_max > 0 and (target <= 0 or mapped_max > target):
            rows = self._gate_rows('reclaim_excluding', block_ids=[])
            reclaimed += sum(int(r.get('reclaimed') or 0) for r in rows)
            if rows:
                mapped_max, free_min = self._rank_mapped_and_free(rows)
                target = self._shrink_mapped_target(
                    shrink, mapped=mapped_max, free_now=free_min)
        stale_ids, _ = self._poll_tp_host_backed()
        if stale_ids:
            self._drop_tp_host_blocks(stale_ids)
        host_backed = list(getattr(self, '_tp_host_backed', ()))
        if (host_backed and mapped_max > 0
                and (target <= 0 or mapped_max > target)):
            rows = self._gate_rows('reclaim_excluding', block_ids=host_backed)
            reclaimed += sum(int(r.get('reclaimed') or 0) for r in rows)
            if rows:
                mapped_max, free_min = self._rank_mapped_and_free(rows)
                target = self._shrink_mapped_target(
                    shrink, mapped=mapped_max, free_now=free_min)
        # A logical block estimate can understate the number needed to free
        # physical pages, especially when storages use different page layouts.
        # Finish a bounded series at this step boundary: resuming decode after
        # a partial ACK lets new mappings consume the released bytes again.
        for _ in range(8):
            target = self._shrink_mapped_target(
                shrink, mapped=mapped_max, free_now=free_min)
            if mapped_max <= 0 or (target > 0 and mapped_max <= target):
                break
            base_limit = self._shrink_blocks(
                shrink, mapped=mapped_max, target=target)
            limit = base_limit
            if observed_per_block and target > 0 and base_limit > 0:
                deficit = mapped_max - target
                observed_limit = (
                    (deficit + observed_per_block - 1) // observed_per_block)
                # Shared 2 MiB pages can make round-1 yield tiny; cap single-round
                # growth so round 2 does not wipe most of the prefix cache at once.
                limit = max(limit, min(observed_limit, max(2 * base_limit, 64)))
            extra = self._evict_cold_prefixes(limit) if limit > 0 else []
            if not extra:
                break
            evicted += extra
            eviction_rounds += 1
            rows = self._gate_rows(
                'reclaim_excluding', block_ids=list(evicted) + host_backed)
            reclaimed += sum(int(r.get('reclaimed') or 0) for r in rows)
            if not rows:
                break
            mapped_max, free_min = self._rank_mapped_and_free(rows)
            observed = min(int(r.get('reclaimed') or 0) for r in rows) // len(extra)
            if observed > 0:
                observed_per_block = (observed if observed_per_block is None
                                      else min(observed_per_block, observed))
        target = self._shrink_mapped_target(
            shrink, mapped=mapped_max, free_now=free_min)
        gen = shrink.get('generation')
        running = getattr(self, 'running', None) or ()
        # A single preemption round rarely frees enough physical pages:
        # preemption only changes logical blocks, and mapped bytes drop only
        # after the next step ships ownership and the worker reclaims them.
        # Allow a bounded sequence of preempt -> step -> re-probe rounds.
        try:
            max_rounds = max(1, int(os.getenv(
                'KVCACHED_NATIVE_SHRINK_PREEMPT_ROUNDS', '3')))
        except ValueError:
            max_rounds = 3
        if getattr(self, '_shrink_preempt_gen', None) != gen:
            self._shrink_preempt_gen = gen
            self._shrink_preempt_rounds = 0
        rounds = getattr(self, '_shrink_preempt_rounds', 0)
        if (getattr(self, '_sleep_burst', False)
                and mapped_max > 0 and (target <= 0 or mapped_max > target)
                and len(running) > 1 and rounds < max_rounds):
            can_free = False
            for candidate in running:
                try:
                    if self._request_blocks_can_be_freed(candidate):
                        can_free = True
                        break
                except Exception:  # noqa: BLE001
                    continue
            if can_free:
                self._shrink_preempt_rounds = rounds + 1
                self._shrink_needs_preempt_gen = gen
                print('KVCACHED_NATIVE_SHRINK_DEFER_PREEMPT ' + json.dumps(dict(
                    generation=gen, mapped_bytes=mapped_max,
                    target_bytes=target, free_bytes=free_min,
                    round=rounds + 1, max_rounds=max_rounds)), flush=True)
                return
        self._shrink_needs_preempt_gen = None
        native_gate.ack_shrink(shrink['generation'], mapped_max, free_min)
        print('KVCACHED_NATIVE_SHRINK ' + json.dumps(dict(
            role=native_gate.role(), tp_ranks=len(rows),
            blocks=len(evicted), eviction_rounds=eviction_rounds, offload_bytes=0,
            reclaimed_bytes=reclaimed, mapped_bytes=mapped_max,
            free_bytes=free_min, generation=shrink['generation'])), flush=True)

    def _apply_shrink(self, shrink, limit):
        """Evict cold prefixes, retire their pages and answer the controller.

        Called both at an empty step and between busy steps: the peer must get
        a truthful mapped-bytes answer before the controller wakes it.
        """
        moved = 0
        target = self._shrink_mapped_target(shrink)
        evicted = []
        reclaimed = 0
        if os.getenv('KVCACHED_NATIVE_HANDOFF_OFFLOAD') == '1':
            # A host round trip only pays for prefixes that will be useful
            # again (0.9 s/GB moved vs 1.75 s/GB recomputed). Drop the cold
            # ones outright first; only the freshest are worth preserving.
            for _ in range(8):
                if target > 0 and native_gate.mapped_bytes() <= target:
                    break
                chunk = self._evict_cold_prefixes(limit)
                if not chunk:
                    break
                evicted += chunk
                reclaimed += native_gate.reclaim_excluding(
                    list(native_gate.offloaded_block_ids()) + evicted)
            for _ in range(8):
                if target > 0 and native_gate.mapped_bytes() <= target:
                    break
                chunk = self._offload_warm_prefixes(limit)
                if chunk <= 0:
                    break
                moved += chunk
        if target > 0 and native_gate.mapped_bytes() > target:
            # Retire every page the engine does not own any more (evicted or
            # garbage pages still mapped from earlier steps), without pulling
            # the host-backed prefixes back.
            reclaimed += native_gate.reclaim_excluding(
                list(native_gate.offloaded_block_ids()) + evicted)
        if target > 0 and native_gate.mapped_bytes() > target:
            # Still short: evict more rather than leave the peer without room.
            extra = self._evict_cold_prefixes(limit)
            evicted += extra
            reclaimed += native_gate.reclaim_excluding(
                list(native_gate.offloaded_block_ids()) + evicted)
        mapped = native_gate.mapped_bytes()
        free = native_gate.device_free_bytes()
        native_gate.ack_shrink(shrink['generation'], mapped, free)
        print('KVCACHED_NATIVE_SHRINK ' + json.dumps(dict(
            role=native_gate.role(), blocks=len(evicted),
            offload_bytes=moved, reclaimed_bytes=reclaimed,
            mapped_bytes=mapped, free_bytes=free,
            generation=shrink['generation'])), flush=True)

    def _shrink_blocks(self, shrink, *, mapped=None, target=None):
        """Cold blocks to evict so mapped bytes fall to the requested target.

        A request without a target keeps the old "all evictable" behaviour.
        When a positive target is already met, zero blocks need eviction.
        The per-block estimate divides the currently mapped bytes by the pool's
        block count; blocks whose pages are not mapped make it a lower bound,
        so the caller re-reads mapped bytes after the transition and reports
        the actual result.
        """
        if mapped is None:
            mapped = native_gate.mapped_bytes()
        if target is None:
            target = self._shrink_mapped_target(shrink, mapped=mapped)
        if target <= 0:
            return (1 << 20)
        if mapped <= target:
            return 0
        try:
            pool = self.kv_cache_manager.coordinator.block_pool
            total = max(1, int(getattr(pool, 'num_gpu_blocks', 0) or 0))
        except Exception:  # noqa: BLE001
            return (1 << 20)
        per_block = max(1, mapped // total)
        return max(1, (mapped - target) // per_block + 1)

    def _install_active_zone_allocator(self, pool, cutoff, page_blocks=16):
        """Index free blocks in O(1) buckets to bias new growth to low zone.

        Note: this only biases new block allocations and cold-prefix eviction;
        already-allocated blocks do not migrate when requests complete, so high
        zone cold reclaim remains a soft bias rather than a hard guarantee.
        Priority order: low_uncached -> high_uncached -> low_cached -> high_cached.
        """
        from collections import OrderedDict

        queue = getattr(pool, 'free_block_queue', None)
        head = getattr(queue, 'fake_free_list_head', None)
        tail = getattr(queue, 'fake_free_list_tail', None)
        orig_popleft_n = getattr(queue, 'popleft_n', None)
        orig_remove = getattr(queue, 'remove', None)
        if (queue is None or head is None or tail is None
                or orig_popleft_n is None or orig_remove is None):
            return
        self._active_zone_cutoff = int(cutoff)
        self._active_zone_page_blocks = max(1, int(page_blocks))

        low_uncached = OrderedDict()
        high_uncached = OrderedDict()
        low_cached = OrderedDict()
        high_cached = OrderedDict()
        by_id = {}
        aliases = getattr(pool, 'cached_block_hashes_by_block', None)
        cutoff_val = int(cutoff)

        def classify(block):
            live_aliases = (aliases if aliases is not None
                            else getattr(pool, 'cached_block_hashes_by_block', None))
            is_cached = (getattr(block, 'block_hash', None) is not None
                         or (live_aliases is not None
                             and bool(live_aliases.get(block.block_id))))
            if block.block_id < cutoff_val:
                return low_cached if is_cached else low_uncached
            return high_cached if is_cached else high_uncached

        def drop_block(bid):
            bucket = by_id.pop(bid, None)
            if bucket is not None:
                bucket.pop(bid, None)

        def track_block(block, *, front=False):
            bid = block.block_id
            drop_block(bid)
            bucket = classify(block)
            bucket[bid] = block
            if front:
                bucket.move_to_end(bid, last=False)
            by_id[bid] = bucket

        node = head.next_free_block
        while node is not None and node is not tail:
            track_block(node)
            node = node.next_free_block

        orig_append = getattr(queue, 'append', None)
        if orig_append is not None:
            def indexed_append(block):
                orig_append(block)
                track_block(block)
            queue.append = indexed_append

        orig_append_n = getattr(queue, 'append_n', None)
        if orig_append_n is not None:
            def indexed_append_n(blocks):
                orig_append_n(blocks)
                for block in blocks:
                    track_block(block)
            queue.append_n = indexed_append_n

        orig_prepend_n = getattr(queue, 'prepend_n', None)
        if orig_prepend_n is not None:
            def indexed_prepend_n(blocks):
                orig_prepend_n(blocks)
                for block in reversed(blocks):
                    track_block(block, front=True)
            queue.prepend_n = indexed_prepend_n

        def indexed_remove(block):
            orig_remove(block)
            drop_block(block.block_id)
        queue.remove = indexed_remove

        orig_popleft = getattr(queue, 'popleft', None)
        if orig_popleft is not None:
            def indexed_popleft():
                block = orig_popleft()
                drop_block(block.block_id)
                return block
            queue.popleft = indexed_popleft

        orig_evict = getattr(pool, 'evict_blocks', None)
        if orig_evict is not None:
            def indexed_evict_blocks(block_ids):
                orig_evict(block_ids)
                for bid in block_ids:
                    old = by_id.get(bid)
                    if (old is not None and old is not low_uncached
                            and old is not high_uncached):
                        block = old.pop(bid, None)
                        if block is not None:
                            target = (low_uncached if bid < cutoff_val
                                      else high_uncached)
                            target[bid] = block
                            by_id[bid] = target
            pool.evict_blocks = indexed_evict_blocks

        def partitioned_popleft_n(n):
            if n <= 0:
                return []
            if n > int(getattr(queue, 'num_free_blocks', 0)):
                raise ValueError(f'Cannot get {n} free blocks from the pool')
            chosen = []
            for bucket in (low_uncached, high_uncached,
                           low_cached, high_cached):
                while bucket and len(chosen) < n:
                    bid, block = bucket.popitem(last=False)
                    by_id.pop(bid, None)
                    chosen.append(block)
                if len(chosen) >= n:
                    break
            for block in chosen:
                orig_remove(block)
            if len(chosen) < n:
                extra = orig_popleft_n(n - len(chosen))
                for block in extra:
                    drop_block(block.block_id)
                chosen.extend(extra)
            return chosen

        queue.popleft_n = partitioned_popleft_n

    def _select_cold_nodes(self, limit=None, warm=False):
        """Evictable prefix nodes, coldest-first or freshest-first.

        ``warm=False`` returns the least recently useful nodes: the right
        victims for eviction. ``warm=True`` returns the freshest ones, which
        are the only prefixes whose host round trip can pay for itself.
        Only called at an empty scheduling point; active blocks, reuse watchers
        and hash aliases are never touched.
        """
        if limit is None:
            try:
                limit = int(os.getenv('KVCACHED_NATIVE_IDLE_PREFIX_EVICT', '8'))
            except ValueError:
                return []
        if limit <= 0:
            return []
        pool = self.kv_cache_manager.coordinator.block_pool
        aliases = pool.cached_block_hashes_by_block
        queue = pool.free_block_queue
        head = getattr(queue, 'fake_free_list_head', None)
        tail = getattr(queue, 'fake_free_list_tail', None)
        if head is None or tail is None:
            nodes = queue.get_all_free_blocks()
        else:
            nodes = []
            node = head.next_free_block
            while node is not None and node is not tail:
                nodes.append(node)
                node = node.next_free_block
        tracker = self._prefix_value
        locality = getattr(self, '_page_locality', None)
        zone_cutoff = int(getattr(self, '_active_zone_cutoff', 0) or 0)
        page_grouped = (not warm and tracker is None and zone_cutoff > 0)
        now = self._semantic_clock()
        candidates = []
        order = []
        by_id = {}
        offloaded = (set(native_gate.offloaded_block_ids())
                     | set(getattr(self, '_tp_host_backed', ())))
        for node in nodes:
            if (not node.is_null and node.ref_cnt == 0
                    and node.block_id not in offloaded
                    and node.block_id not in pool._reuse_watchers
                    and (node.block_hash is not None
                         or aliases.get(node.block_id))):
                by_id[node.block_id] = node
                if tracker is None:
                    # Free-queue order is least-recent-first, so the tail is
                    # the freshest half of the cache.
                    order.append(node.block_id)
                    if (not page_grouped and locality is None and not warm
                            and not self._semantic_evict_enabled()
                            and len(order) >= limit):
                        break
                else:
                    # First sighting starts the idle clock; later hits reset it.
                    tracker.observe(node.block_id, now)
                    candidates.append((tracker.score(node.block_id, now),
                                       node.block_id))
        semantic_evict = (self._semantic_evict_enabled()
                          and not warm and tracker is None)
        if semantic_evict:
            order, non_pinned = self._partition_semantic_order(order, now)
        if tracker is not None:
            if warm:
                chosen = native_value.select_preserved(candidates, limit)
            else:
                chosen = native_value.select_evictions(
                    candidates, limit, native_value.floor_blocks(),
                    # ``aliases`` is empty in this vLLM build, and a zero
                    # cached-block count made the budget zero: the tracker
                    # path then evicted nothing and every shrink was a no-op.
                    max(len(aliases), len(by_id)))
        elif semantic_evict and locality is not None:
            pool_cand = (
                order[:len(order)] if not non_pinned else non_pinned)
            chosen = list(locality.select_cold(pool_cand, limit) or ())
            if len(chosen) < limit:
                picked = set(chosen)
                for bid in order:
                    if bid not in picked:
                        chosen.append(bid)
                        picked.add(bid)
                        if len(chosen) >= limit:
                            break
        elif locality is not None and not warm:
            chosen = locality.select_cold(order, limit) or order[:limit]
        elif page_grouped:
            page_blocks = max(1, int(getattr(
                self, '_active_zone_page_blocks', 16) or 16))
            group_order = non_pinned if semantic_evict else order
            high_pages = {}
            low_blocks = []
            for rank, bid in enumerate(group_order):
                if bid >= zone_cutoff:
                    pid = bid // page_blocks
                    bucket = high_pages.get(pid)
                    if bucket is None:
                        high_pages[pid] = [rank, [bid]]
                    else:
                        bucket[1].append(bid)
                else:
                    low_blocks.append(bid)
            sorted_pages = sorted(
                high_pages.values(),
                key=lambda entry: (-len(entry[1]), entry[0]),
            )
            chosen = []
            for _rank, bids in sorted_pages:
                for bid in bids:
                    chosen.append(bid)
                    if len(chosen) >= limit:
                        break
                if len(chosen) >= limit:
                    break
            if len(chosen) < limit:
                chosen.extend(low_blocks[:limit - len(chosen)])
            if semantic_evict and len(chosen) < limit:
                picked = set(chosen)
                for bid in order:
                    if bid not in picked:
                        chosen.append(bid)
                        picked.add(bid)
                        if len(chosen) >= limit:
                            break
        else:
            chosen = order[-limit:] if warm else order[:limit]
        seen = set()
        result = []
        for block_id in chosen:
            if block_id not in seen and block_id in by_id:
                seen.add(block_id)
                result.append(by_id[block_id])
        return result

    def _evict_cold_prefixes(self, limit=None):
        """Evict idle prefix blocks; return the block ids that left the pool."""
        nodes = self._select_cold_nodes(limit)
        if not nodes:
            return []
        block_ids = {node.block_id for node in nodes}
        # A block that leaves the cache must not keep a host copy: its pages
        # can be reassigned to a different prefix.
        native_gate.drop_offloaded(block_ids)
        pool = self.kv_cache_manager.coordinator.block_pool
        pool.evict_blocks(block_ids)
        self._clear_semantic_marks(block_ids)
        if self._prefix_value is not None:
            self._prefix_value.forget(block_ids)
        return list(block_ids)

    def _offload_warm_prefixes(self, limit=None):
        """Move the freshest prefix pages to host; the blocks stay registered.

        Only a prefix that will be useful again repays a host round trip; the
        cold ones are evicted outright (see _evict_cold_prefixes).
        """
        nodes = self._select_cold_nodes(limit, warm=True)
        hashes = {}
        for node in nodes:
            block_hash = getattr(node, 'block_hash', None)
            if block_hash is not None:
                hashes[node.block_id] = block_hash
        if not hashes:
            return 0
        return native_gate.offload_blocks(hashes)

    def _relieve_before_restore(self):
        """Free idle prefixes before a lookup decides what can come back.

        Eviction, not offload: the measured cost of a host round trip
        (1.11 s/GB down + 1.11 s/GB up) is higher than recomputing the prefix
        (1.75 s/GB at this model's prefill rate), and relief-selected blocks
        are the coldest ones. The honest split in the C=12 run was 204 GB of
        shrink offload against 129 GB of relief churn; the churn is what this
        removes, while the shrink still preserves the prefixes worth keeping.
        """
        if not native_gate.installed():
            return
        now = time.monotonic()
        if now - self._relief_last < self._relief_interval_s:
            return
        self._relief_last = now
        try:
            import torch
            free, _total = torch.npu.mem_get_info()
        except Exception:  # noqa: BLE001
            return
        if int(free) >= self._relief_free_bytes:
            return
        evicted = self._evict_cold_prefixes(self._relief_blocks)
        if evicted:
            print('KVCACHED_NATIVE_RELIEF ' + json.dumps(dict(
                evicted_blocks=len(evicted), free_bytes=int(free),
                host_bytes=native_gate.offload_status()['bytes'])), flush=True)

    @staticmethod
    def _extract_block_ids(new_blocks):
        """Extract flat integer block ids from KVCacheBlocks or sequences."""
        raw = (new_blocks.get_block_ids()
               if hasattr(new_blocks, 'get_block_ids') else new_blocks)
        ids = []
        stack = [raw]
        while stack:
            item = stack.pop()
            if isinstance(item, int):
                ids.append(item)
            elif hasattr(item, 'block_id'):
                ids.append(int(item.block_id))
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        return ids

    def _restore_room(self):
        """Device bytes available for host-backed prefixes in this step."""
        if self._restore_credit is None:
            rooms = []
            try:
                import torch
                free, _total = torch.npu.mem_get_info()
                rooms.append(max(0, int(free) - self._restore_reserve))
            except Exception:  # noqa: BLE001
                pass
            budget_room = native_gate.available_budget_bytes()
            if budget_room is not None:
                rooms.append(int(budget_room))
            if not rooms:
                return None
            self._restore_credit = min(rooms)
        return self._restore_credit

    def _admit_restore(self, blocks, block_hash=None):
        """Hit on a host-backed prefix only when it restores cleanly."""
        offloaded = native_gate.offloaded_block_ids()
        if not offloaded:
            return blocks
        wanted = [block for block in blocks if block.block_id in offloaded]
        if not wanted:
            return blocks
        need = sum(native_gate.offloaded_bytes(block.block_id)
                   for block in wanted)
        room = self._restore_room()
        if room is not None and need > room:
            # Recomputation is slower than a restore but bounded per step, and the
            # host copy survives for a later hit. Refusing here is what keeps the
            # engine alive when the peer is awake and the room is small.
            self._restore_skipped += 1
            self._restore_skipped_bytes += need
            self._restore_rejected_total += 1
            self._restore_rejected_bytes_total += need
            self._step_restore_rejected = True
            return None
        if native_gate.installed():
            wanted_hashes = {
                block.block_id: (
                    getattr(block, 'block_hash', None)
                    if getattr(block, 'block_hash', None) is not None
                    else block_hash
                )
                for block in wanted
            }
            result = native_gate.restore_offloaded_result(wanted_hashes)
            still_offloaded = set(native_gate.offloaded_block_ids())
            if (result.get('failed_blocks') or result.get('stale_blocks')
                    or any(block.block_id in still_offloaded
                           for block in wanted)):
                self._restore_skipped += 1
                self._restore_skipped_bytes += need
                self._restore_failed += 1
                self._restore_rejected_total += 1
                self._restore_rejected_bytes_total += need
                self._step_restore_rejected = True
                return None
        if room is not None:
            self._restore_credit = max(0, room - need)
        return blocks

    def _ec_transfer_pending(self, request, num_computed_tokens):
        """Defer waiting requests whose recompute cannot fit after restore failure."""
        parent = getattr(super(), '_ec_transfer_pending', None)
        if parent is not None and parent(request, num_computed_tokens):
            return True
        if (getattr(self, '_restore_gate', False)
                and getattr(self, '_step_restore_rejected', False)
                and native_gate.installed()):
            avail = native_gate.available_budget_bytes()
            if avail is not None:
                tokens_to_recompute = max(
                    0, int(getattr(request, 'num_tokens', 0)) - int(num_computed_tokens))
                block_size = max(
                    1, int(getattr(getattr(self, 'cache_config', None),
                                   'block_size', 16) or 16))
                needed_blocks = (tokens_to_recompute + block_size - 1) // block_size
                per_block_bytes = 0
                try:
                    pool = self.kv_cache_manager.coordinator.block_pool
                    total = int(getattr(pool, 'num_gpu_blocks', 0) or 0)
                    size = int(getattr(getattr(self, 'cache_config', None),
                                       'kv_cache_memory_bytes', 0) or 0)
                    if total > 0 and size > 0:
                        per_block_bytes = size // total
                except Exception:  # noqa: BLE001
                    per_block_bytes = 0
                if per_block_bytes <= 0:
                    per_block_bytes = int(native_gate.block_bytes(0) or 0)
                if (needed_blocks > 0 and per_block_bytes > 0
                        and needed_blocks * per_block_bytes > avail):
                    self._restore_deferred += 1
                    self._restore_deferred_total += 1
                    return True
        return False

    def _release_cold_prefix(self, limit=None):
        evicted = self._evict_cold_prefixes(limit)
        if evicted:
            print('KVCACHED_NATIVE_IDLE_EVICT ' + json.dumps(dict(
                blocks=len(evicted), limit=limit,
                headroom_bytes=getattr(self, '_gate_headroom_bytes', None),
                reserve_bytes=self._maintenance_reserve_bytes())), flush=True)
        return len(evicted)

    @staticmethod
    def _semantic_evict_enabled():
        return os.getenv('KVCACHED_NATIVE_SEMANTIC_EVICT', '0') == '1'

    @staticmethod
    def _semantic_ttl_seconds():
        try:
            return max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_SEMANTIC_TTL_S', '5.0')))
        except ValueError:
            return 5.0

    def _semantic_clock(self):
        clock = getattr(self, '_semantic_clock_fn', None)
        return clock() if callable(clock) else time.monotonic()

    def _partition_semantic_order(self, order, now):
        finished_set = getattr(self, '_semantic_finished_blocks', None)
        ttl_pins = getattr(self, '_semantic_ttl_pins', None)
        if not finished_set and not ttl_pins:
            return order, order
        tier_finished = []
        tier_cold = []
        tier_pinned = []
        for bid in order:
            if finished_set and bid in finished_set:
                tier_finished.append(bid)
                continue
            exp = ttl_pins.get(bid) if ttl_pins is not None else None
            if exp is not None:
                if now < exp:
                    tier_pinned.append(bid)
                    continue
                ttl_pins.pop(bid, None)
            tier_cold.append(bid)
        non_pinned = tier_finished + tier_cold
        return non_pinned + tier_pinned, non_pinned

    def _mark_semantic_finished(self, block_ids):
        ids = [int(bid) for bid in block_ids]
        if not ids:
            return
        finished = getattr(self, '_semantic_finished_blocks', None)
        if finished is None:
            finished = self._semantic_finished_blocks = set()
        ttl_pins = getattr(self, '_semantic_ttl_pins', None)
        for bid in ids:
            finished.add(bid)
            if ttl_pins is not None:
                ttl_pins.pop(bid, None)
        locality = getattr(self, '_page_locality', None)
        if locality is not None:
            locality.mark_finished(ids)

    def _mark_semantic_ttl(self, block_ids, ttl_s=None):
        ids = [int(bid) for bid in block_ids]
        if not ids:
            return
        ttl = self._semantic_ttl_seconds() if ttl_s is None else float(ttl_s)
        if ttl <= 0.0:
            self._clear_semantic_marks(ids)
            return
        expire = self._semantic_clock() + ttl
        finished = getattr(self, '_semantic_finished_blocks', None)
        ttl_pins = getattr(self, '_semantic_ttl_pins', None)
        if ttl_pins is None:
            ttl_pins = self._semantic_ttl_pins = {}
        for bid in ids:
            if finished is not None:
                finished.discard(bid)
            prev = ttl_pins.get(bid, 0.0)
            ttl_pins[bid] = expire if expire > prev else prev
        locality = getattr(self, '_page_locality', None)
        if locality is not None:
            locality.pin_ttl(ids, ttl)

    def _clear_semantic_marks(self, block_ids):
        ids = [int(bid) for bid in block_ids]
        if not ids:
            return
        finished = getattr(self, '_semantic_finished_blocks', None)
        if finished is not None:
            finished.difference_update(ids)
        ttl_pins = getattr(self, '_semantic_ttl_pins', None)
        if ttl_pins is not None:
            for bid in ids:
                ttl_pins.pop(bid, None)
        locality = getattr(self, '_page_locality', None)
        clear = getattr(locality, 'clear_semantic_marks', None)
        if callable(clear):
            clear(ids)

    def _request_block_ids(self, req_id):
        mgr = getattr(self, 'kv_cache_manager', None)
        get_blocks = getattr(mgr, 'get_blocks', None)
        if not callable(get_blocks):
            return ()
        try:
            blocks = get_blocks(req_id)
        except Exception:  # noqa: BLE001
            return ()
        if not blocks:
            return ()
        return tuple(self._extract_block_ids(blocks))

    @staticmethod
    def _classify_finish_reason(req, finish_reason=None, stop_reason=None):
        for candidate in (
                finish_reason, stop_reason,
                getattr(req, 'finish_reason', None),
                getattr(req, 'stop_reason', None),
                getattr(req, 'status', None)):
            if candidate is not None and 'tool' in str(candidate).lower():
                return 'tool_call'
        extra = getattr(getattr(req, 'sampling_params', None),
                        'extra_args', None)
        if isinstance(extra, dict) and (
                extra.get('kvcached_keep_ttl') or extra.get('tool_call')):
            return 'tool_call'
        return 'finished'

    @staticmethod
    def _hot_admit_enabled():
        return os.getenv('KVCACHED_NATIVE_HOT_ADMIT', '0') == '1'

    @staticmethod
    def _hot_admit_config():
        try:
            hot_quota = max(1, int(os.getenv(
                'KVCACHED_NATIVE_HOT_ADMIT_RATIO', '4')))
        except ValueError:
            hot_quota = 4
        try:
            max_wait_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_HOT_ADMIT_MAX_WAIT_S', '15.0')))
        except ValueError:
            max_wait_s = 15.0
        try:
            min_hit_ratio = min(1.0, max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_HOT_ADMIT_MIN_HIT_RATIO', '0.5'))))
        except ValueError:
            min_hit_ratio = 0.5
        try:
            valve_max_new = max(0, int(os.getenv(
                'KVCACHED_NATIVE_HOT_ADMIT_VALVE_MAX_NEW_BLOCKS', '4')))
        except ValueError:
            valve_max_new = 4
        return hot_quota, max_wait_s, min_hit_ratio, valve_max_new

    def _estimate_waiting_request_hit(self, req):
        if isinstance(req, str):
            return 0.0, 0, 0
        total_tokens = int(
            getattr(req, 'num_prompt_tokens', 0)
            or getattr(req, 'num_tokens', 0) or 0)
        computed_tokens = int(
            getattr(req, 'num_computed_tokens', 0)
            or getattr(req, 'num_cached_tokens', 0) or 0)
        mgr = getattr(self, 'kv_cache_manager', None)
        get_computed = getattr(mgr, 'get_computed_blocks', None)
        if computed_tokens <= 0 and callable(get_computed):
            self._probing_waiting_hit = True
            try:
                res = get_computed(req)
                if isinstance(res, tuple) and len(res) >= 2:
                    computed_tokens = max(computed_tokens, int(res[1] or 0))
                elif isinstance(res, int):
                    computed_tokens = max(computed_tokens, int(res))
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._probing_waiting_hit = False
        if total_tokens > 0:
            computed_tokens = min(computed_tokens, total_tokens)
            hit_ratio = computed_tokens / total_tokens
        else:
            hit_ratio = 0.0
        block_size = max(1, int(getattr(
            getattr(self, 'cache_config', None), 'block_size', 16) or 16))
        remaining = max(0, total_tokens - computed_tokens)
        est_new_blocks = (remaining + block_size - 1) // block_size
        return hit_ratio, est_new_blocks, computed_tokens

    def _reorder_waiting_for_hot_admit(self):
        self._waiting_head_is_hot_bypass = False
        self._waiting_hot_req_ids = set()
        if not self._hot_admit_enabled():
            return
        waiting = getattr(self, 'waiting', None)
        if not waiting:
            return
        target = waiting._queue if hasattr(waiting, '_queue') else waiting
        if not (hasattr(target, 'clear') and hasattr(target, 'extend')):
            return
        items = list(target)
        if not items:
            return
        hot_quota, max_wait_s, min_hit_ratio, valve_max_new = (
            self._hot_admit_config())
        mono_now = self._semantic_clock()
        wall_now = None
        starved = []
        hot = []
        cold = []
        for idx, req in enumerate(items):
            if isinstance(req, str):
                cold.append((idx, req))
                continue
            arrival = getattr(req, 'arrival_time', None)
            wait_s = 0.0
            if isinstance(arrival, (int, float)):
                if arrival > 1e9:
                    if wall_now is None:
                        wall_now = time.time()
                    wait_s = max(0.0, wall_now - float(arrival))
                else:
                    wait_s = max(0.0, mono_now - float(arrival))
            hit_ratio, est_new_blocks, _computed = (
                self._estimate_waiting_request_hit(req))
            if max_wait_s > 0.0 and wait_s >= max_wait_s:
                starved.append((-wait_s, idx, req))
            elif hit_ratio >= min_hit_ratio:
                rid = getattr(req, 'request_id', None)
                if rid is not None:
                    self._waiting_hot_req_ids.add(rid)
                hot.append((est_new_blocks, -hit_ratio, idx, req))
            else:
                cold.append((idx, req))
        starved.sort(key=lambda item: (item[0], item[1]))
        hot.sort(key=lambda item: (item[0], item[1], item[2]))
        ordered = [item[2] for item in starved]
        streak = 0 if starved else int(getattr(self, '_admit_hot_streak', 0))
        hi = 0
        ci = 0
        while hi < len(hot) and ci < len(cold):
            if streak >= hot_quota:
                ordered.append(cold[ci][1])
                ci += 1
                streak = 0
            else:
                ordered.append(hot[hi][3])
                hi += 1
                streak += 1
        while hi < len(hot):
            ordered.append(hot[hi][3])
            hi += 1
        while ci < len(cold):
            ordered.append(cold[ci][1])
            ci += 1
        target.clear()
        target.extend(ordered)
        head = ordered[0]
        head_rid = getattr(head, 'request_id', None)
        if head_rid in self._waiting_hot_req_ids:
            _hr, est_new, _comp = self._estimate_waiting_request_hit(head)
            if est_new <= valve_max_new:
                self._waiting_head_is_hot_bypass = True

    def _update_hot_admit_streak(self, output):
        if not self._hot_admit_enabled():
            return
        new_reqs = getattr(output, 'scheduled_new_reqs', None)
        if not new_reqs:
            return
        hot_ids = getattr(self, '_waiting_hot_req_ids', ())
        streak = int(getattr(self, '_admit_hot_streak', 0))
        for req in new_reqs:
            rid = (req if isinstance(req, str)
                   else getattr(req, 'req_id',
                                getattr(req, 'request_id', req)))
            if rid in hot_ids:
                streak += 1
            else:
                streak = 0
        self._admit_hot_streak = streak

    def update_from_output(self, *args, **kwargs):
        semantic = self._semantic_evict_enabled()
        pre_reqs = {}
        pre_blocks = {}
        if semantic:
            for req in (getattr(self, 'running', None) or ()):
                rid = getattr(req, 'request_id', None)
                if rid is not None:
                    bids = self._request_block_ids(rid)
                    if bids:
                        pre_reqs[rid] = req
                        pre_blocks[rid] = bids
        result = super().update_from_output(*args, **kwargs)
        if self._native_admission is not None:
            # Includes the last request: idle engines must return cold capacity
            # without needing another inference request to trigger maintenance.
            self._native_admission.reconcile()
        if semantic and pre_blocks:
            finish_info = {}
            containers = (result.values() if isinstance(result, dict)
                          else ([result] if result is not None else ()))
            for box in containers:
                for out in (getattr(box, 'outputs', None) or ()):
                    rid = getattr(out, 'request_id', None)
                    fr = getattr(out, 'finish_reason', None)
                    sr = getattr(out, 'stop_reason', None)
                    if rid is not None and (fr is not None or sr is not None):
                        finish_info[rid] = (fr, sr)
            still_running = {
                getattr(req, 'request_id', None)
                for req in (getattr(self, 'running', None) or ())}
            waiting = getattr(self, 'waiting', None) or ()
            still_waiting = {getattr(req, 'request_id', None) for req in waiting}
            marked = getattr(self, '_semantic_marked_reqs', None)
            if marked is None:
                marked = self._semantic_marked_reqs = {}
            if len(marked) > 4096:
                marked.clear()
            for rid, bids in pre_blocks.items():
                fr, sr = finish_info.get(rid, (None, None))
                gone = rid not in still_running and rid not in still_waiting
                if fr is None and not gone:
                    continue
                kind = self._classify_finish_reason(
                    pre_reqs.get(rid), fr, sr)
                if kind == 'tool_call':
                    self._mark_semantic_ttl(bids)
                    marked[rid] = 'tool_call'
                else:
                    self._mark_semantic_finished(bids)
                    marked[rid] = 'finished'
        return result

    def finish_requests(self, *args, **kwargs):
        semantic = self._semantic_evict_enabled()
        req_blocks = {}
        req_objs = {}
        if semantic:
            raw_ids = args[0] if args else kwargs.get('request_ids')
            if isinstance(raw_ids, str):
                raw_ids = (raw_ids,)
            reqs = getattr(self, 'requests', None) or {}
            running_map = {
                getattr(req, 'request_id', None): req
                for req in (getattr(self, 'running', None) or ())}
            for rid in (raw_ids or ()):
                bids = self._request_block_ids(rid)
                if bids:
                    req_blocks[rid] = bids
                    req_objs[rid] = reqs.get(rid) or running_map.get(rid)
        result = super().finish_requests(*args, **kwargs)
        admission = getattr(self, '_native_admission', None)
        if admission is not None:
            admission.reconcile()
        if semantic and req_blocks:
            marked = getattr(self, '_semantic_marked_reqs', None)
            if marked is None:
                marked = self._semantic_marked_reqs = {}
            fin_status = (args[1] if len(args) > 1
                          else kwargs.get('finished_status'))
            for rid, bids in req_blocks.items():
                if marked.get(rid) == 'tool_call':
                    continue
                if self._classify_finish_reason(
                        req_objs.get(rid), fin_status) == 'tool_call':
                    self._mark_semantic_ttl(bids)
                    marked[rid] = 'tool_call'
                else:
                    self._mark_semantic_finished(bids)
                    marked[rid] = 'finished'
        return result
