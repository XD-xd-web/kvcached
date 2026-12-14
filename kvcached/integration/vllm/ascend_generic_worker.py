# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native V2 Ascend adapter for generic storage residency contracts.

Pair with NativeResidencyScheduler; legacy autopatches must be disabled.
Native layout construction and native logical/cache ownership remain intact.
This experimental entry point reports evidence, not a universal support claim.
"""

import json
import os
import threading
import time
from contextlib import nullcontext
from functools import wraps

import torch
from vllm_ascend.worker.worker import NPUWorker

from kvcached.integration.vllm import native_gate
from kvcached.integration.vllm.native_storage import NativeByteAllocation, NativeMetadataViews, NativeStorageArena
from kvcached.integration.vllm.native_residency import dummy_state_owners
from kvcached.residency import ResidencyOwners
from kvcached.capacity_relief import is_capacity_rejection
from kvcached.native_capacity import NativeBudget, NativeBudgetState

# The vLLM CPU offload connector runs inside this process; its copies must be
# coordinated with the native VMM pages. The registry below is filled by the
# worker once its arena exists, and the wrappers installed on the connector
# consult it at call time.
_NATIVE_CONNECTOR_WORKER = None
# Tensor views of the connector's NPU and pinned-host KV caches, captured from
# the backend init so copies can use torch's proven block-copy path instead of
# raw aclrtMemcpyBatchAsync on VMM-backed pages.
_CONNECTOR_TENSORS = {}


def _connector_layout(worker):
    owners = getattr(worker, 'native_owners', None)
    layout = getattr(owners, 'layout', None)
    return owners, layout


def _connector_block_pairs(layout, block_ids):
    """Validate (group, block) pairs across every cache group of the pool."""
    pairs = []
    counts = getattr(layout, 'block_counts', {})
    for bid in block_ids:
        try:
            bid = int(bid)
        except (TypeError, ValueError):
            continue
        for group in getattr(layout, 'groups', ()):
            if bid < int(counts.get(group, 0)):
                pairs.append((int(group), bid))
    return frozenset(pairs)


def _connector_ensure_load(conn):
    """Map every destination page before the connector issues its H2D copy."""
    meta = getattr(conn, '_connector_metadata', None)
    blocks = getattr(meta, 'load_gpu_blocks', None) if meta is not None else None
    if not blocks:
        return
    native = _NATIVE_CONNECTOR_WORKER
    if native is None:
        raise RuntimeError('connector-io: native worker is not registered')
    arena = getattr(native, 'native_arena', None)
    _owners, layout = _connector_layout(native)
    if arena is None or layout is None:
        raise RuntimeError('connector-io: native arena is not ready for load')
    pairs = _connector_block_pairs(layout, blocks)
    if not pairs:
        return
    wanted = {key: set(offsets)
              for key, offsets in layout.pages_for(pairs).items()}
    arena.ensure(wanted)


def _connector_pin_store(conn):
    """Protect store source pages until the worker reports copy completion."""
    meta = getattr(conn, '_connector_metadata', None)
    if meta is None:
        return
    blocks = getattr(meta, 'store_gpu_blocks', None)
    event = getattr(meta, 'store_event', -1)
    if not blocks or event is None or int(event) < 0:
        return
    owners, layout = _connector_layout(_NATIVE_CONNECTOR_WORKER)
    if owners is None or layout is None:
        return
    identity = 'connector-store-%d' % int(event)
    if identity in getattr(owners, '_executions', {}):
        return
    pairs = _connector_block_pairs(layout, blocks)
    if not pairs:
        return
    owners.begin_execution(
        identity, pairs,
        lambda e=int(event): bool(
            getattr(conn, '_completed_store_events', {}).get(e)))
    owners.collect_completed()


def _connector_release_completed(conn):
    owners, _layout = _connector_layout(_NATIVE_CONNECTOR_WORKER)
    if owners is not None:
        owners.collect_completed()


def _connector_copy_done(event_idx, events_list):
    start = time.monotonic()

    def _done():
        for idx, event in list(events_list):
            if idx != event_idx:
                continue
            try:
                return bool(event.query())
            except Exception:  # noqa: BLE001
                return False
        # The worker polls and clears completed events; once the record is
        # gone the copy is finished, but not before the loop had a chance to
        # append it.
        return (time.monotonic() - start) > 2.0
    return _done


def _connector_block_diag(src_id, dst_id, params, is_store):
    """Collect the four facts that decide why a block copy fails."""
    native = _NATIVE_CONNECTOR_WORKER
    _owners, layout = _connector_layout(native)
    info = {'src': int(src_id), 'dst': int(dst_id)}
    pages = {}
    try:
        gpu_id = int(src_id) if is_store else int(dst_id)
        pairs = _connector_block_pairs(layout, [gpu_id])
        pages = layout.pages_for(pairs)
    except Exception as error:  # noqa: BLE001
        info['pages_error'] = repr(error)[:80]
    arena = getattr(native, 'native_arena', None)
    mapped = getattr(getattr(arena, 'residency', None), 'mapped', None)
    if mapped is not None and pages:
        missing = total = 0
        for key, offsets in pages.items():
            have = mapped.get(key, ())
            for offset in offsets:
                total += 1
                if offset not in have:
                    missing += 1
        info['pages_total'] = total
        info['pages_missing'] = missing
    try:
        import numpy as np
        page = int(os.getenv('KVCACHED_NATIVE_PAGE_SIZE_MB', '4')) << 20
        bases_src = np.asarray(params.src_bases)
        bases_dst = np.asarray(params.dst_bases)
        sizes = np.asarray(params.bpb)
        crosses = 0
        for idx in range(len(sizes)):
            size = int(sizes[idx])
            sp = int(bases_src[idx]) + int(src_id) * size
            dp = int(bases_dst[idx]) + int(dst_id) * size
            if (sp % page) + size > page or (dp % page) + size > page:
                crosses += 1
        info['crosses_vmm_page'] = crosses
    except Exception as error:  # noqa: BLE001
        info['cross_error'] = repr(error)[:80]
    try:
        import ctypes
        import numpy as np
        import torch
        lib = ctypes.CDLL('libascendcl.so')
        size = int(np.asarray(params.bpb)[0])
        sp = int(np.asarray(params.src_bases)[0]) + int(src_id) * size
        dp = int(np.asarray(params.dst_bases)[0]) + int(dst_id) * size
        stream = torch.npu.current_stream()
        handle = getattr(stream, 'npu_stream', None)
        if handle is None:
            handle = getattr(stream, 'cuda_stream', None)
        kind = 2 if is_store else 1  # ACL_MEMCPY_DEVICE_TO_HOST / HOST_TO_DEVICE
        rc = lib.aclrtMemcpyAsync(
            ctypes.c_void_p(dp), ctypes.c_size_t(size),
            ctypes.c_void_p(sp), ctypes.c_size_t(size),
            ctypes.c_int(kind), ctypes.c_void_p(handle))
        info['aclrt_rc'] = int(rc)
        if rc == 0 and handle is not None:
            info['aclrt_sync'] = int(lib.aclrtSynchronizeStream(
                ctypes.c_void_p(handle)))
    except Exception as error:  # noqa: BLE001
        info['aclrt_error'] = repr(error)[:120]
    return info


def _connector_prepare_copy(src_blocks, dst_blocks, is_store, event_idx,
                            events_list):
    """Ensure load targets and pin both directions until the copy completes.

    Loads write into freshly allocated blocks, so their pages must be mapped
    before the H2D copy. Stores read source blocks which the scheduler may
    have released; the copy fence keeps those pages mapped for the release
    window, and this pin keeps them mapped while the copy is in flight.
    """
    native = _NATIVE_CONNECTOR_WORKER
    owners, layout = _connector_layout(native)
    if owners is None or layout is None:
        return
    gpu_blocks = src_blocks if is_store else dst_blocks
    pairs = _connector_block_pairs(layout, gpu_blocks)
    if not pairs:
        print('KVCACHED_CONNECTOR_COPY_EMPTY ' + json.dumps(dict(
            is_store=bool(is_store), event=int(event_idx),
            blocks=len(gpu_blocks or ()))), flush=True)
        return
    if not is_store:
        arena = getattr(native, 'native_arena', None)
        if arena is not None:
            wanted = {key: set(offsets)
                      for key, offsets in layout.pages_for(pairs).items()}
            try:
                arena.ensure(wanted)
            except Exception as error:  # noqa: BLE001
                print('KVCACHED_CONNECTOR_ENSURE_FAILED ' + json.dumps(dict(
                    event=int(event_idx), pairs=len(pairs),
                    error=repr(error)[:160])), flush=True)
                raise
    identity = 'connector-io-%d-%d' % (int(event_idx),
                                       1 if is_store else 0)
    if identity in getattr(owners, '_executions', {}):
        return
    owners.begin_execution(identity, pairs,
                           _connector_copy_done(int(event_idx), events_list))
    owners.collect_completed()
    print('KVCACHED_CONNECTOR_COPY ' + json.dumps(dict(
        is_store=bool(is_store), event=int(event_idx),
        blocks=len(gpu_blocks or ()), pairs=len(pairs))), flush=True)


def _install_connector_io_patches(worker):
    """Install page ensure/pin hooks on the connector and its NPU DMA backend.

    The Ascend worker overrides ``get_finished`` and launches copies through
    ``NPUDmaCopyBackend.launch_copy`` directly, so that backend is the only
    choke point both directions pass through.
    """
    global _NATIVE_CONNECTOR_WORKER
    _NATIVE_CONNECTOR_WORKER = worker
    installed = False
    try:
        from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker
    except Exception:  # noqa: BLE001
        SimpleCPUOffloadWorker = None
    if (SimpleCPUOffloadWorker is not None
            and not getattr(SimpleCPUOffloadWorker, '_kvcached_io_patch',
                            False)):
        original_start = SimpleCPUOffloadWorker.start_load_kv
        original_wait = SimpleCPUOffloadWorker.wait_for_save
        original_finished = SimpleCPUOffloadWorker.get_finished

        def start_load_kv(self):
            _connector_ensure_load(self)
            return original_start(self)

        def wait_for_save(self):
            _connector_pin_store(self)
            return original_wait(self)

        def get_finished(self, finished_req_ids):
            result = original_finished(self, finished_req_ids)
            _connector_release_completed(self)
            return result

        SimpleCPUOffloadWorker.start_load_kv = start_load_kv
        SimpleCPUOffloadWorker.wait_for_save = wait_for_save
        SimpleCPUOffloadWorker.get_finished = get_finished
        SimpleCPUOffloadWorker._kvcached_io_patch = True
        installed = True
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.copy_backend import (
            NPUDmaCopyBackend)
    except Exception:  # noqa: BLE001
        NPUDmaCopyBackend = None
    if (NPUDmaCopyBackend is not None
            and not getattr(NPUDmaCopyBackend, '_kvcached_io_patch', False)):
        original_copy = NPUDmaCopyBackend.launch_copy

        def launch_copy(self, src_blocks, dst_blocks, is_store, event_idx,
                        events_list, wait_event=None):
            _connector_prepare_copy(src_blocks, dst_blocks, is_store,
                                    event_idx, events_list)
            return original_copy(self, src_blocks, dst_blocks, is_store,
                                 event_idx, events_list, wait_event)

        NPUDmaCopyBackend.launch_copy = launch_copy
        original_init = NPUDmaCopyBackend.init

        def init(self, npu_caches, cpu_caches, device, load_stream,
                 store_stream):
            _CONNECTOR_TENSORS['gpu'] = list(npu_caches.values())
            _CONNECTOR_TENSORS['cpu'] = list(cpu_caches.values())
            return original_init(self, npu_caches, cpu_caches, device,
                                 load_stream, store_stream)

        NPUDmaCopyBackend.init = init
        NPUDmaCopyBackend._kvcached_io_patch = True
        print('KVCACHED_NATIVE_CONNECTOR_ASCEND_PATCH_INSTALLED', flush=True)
        installed = True
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple import (
            copy_backend as _copy_backend)
    except Exception:  # noqa: BLE001
        _copy_backend = None
    if (_copy_backend is not None
            and not getattr(_copy_backend, '_kvcached_copy_patch', False)):
        original_blocks = _copy_backend.copy_blocks

        def copy_blocks(src_ids, dst_ids, params):
            gpu = _CONNECTOR_TENSORS.get('gpu')
            cpu = _CONNECTOR_TENSORS.get('cpu')
            if gpu and cpu and len(gpu) == len(cpu):
                import torch
                is_store = int(getattr(params, 'direction', 1)) == 1
                try:
                    with torch.no_grad():
                        for gpu_view, cpu_view in zip(gpu, cpu):
                            for sid, did in zip(src_ids, dst_ids):
                                if is_store:
                                    cpu_view[did].copy_(gpu_view[sid],
                                                        non_blocking=True)
                                else:
                                    gpu_view[did].copy_(cpu_view[sid],
                                                        non_blocking=True)
                    return
                except Exception as error:  # noqa: BLE001
                    print('KVCACHED_CONNECTOR_TENSOR_COPY_FAILED '
                          + repr(error)[:160], flush=True)
            try:
                return original_blocks(src_ids, dst_ids, params)
            except Exception as error:  # noqa: BLE001
                _owners, layout = _connector_layout(_NATIVE_CONNECTOR_WORKER)
                counts = getattr(layout, 'block_counts', {}) if layout else {}
                groups = tuple(getattr(layout, 'groups', ())) if layout else ()

                def _groups(bid):
                    return [int(g) for g in groups
                            if bid < int(counts.get(g, 0))]

                failed = []
                for sid, did in zip(src_ids, dst_ids):
                    try:
                        original_blocks([sid], [did], params)
                    except Exception as inner:  # noqa: BLE001
                        diag = {}
                        try:
                            diag = _connector_block_diag(
                                int(sid), int(did), params,
                                bool(int(getattr(params, 'direction', 1)) == 1))
                        except Exception as derr:  # noqa: BLE001
                            diag = {'diag_error': repr(derr)[:80]}
                        failed.append([int(sid), int(did), _groups(int(sid)),
                                       _groups(int(did)),
                                       repr(inner)[:80], diag])
                print('KVCACHED_CONNECTOR_COPY_PARTIAL ' + json.dumps(dict(
                    direction=int(getattr(params, 'direction', -1)),
                    blocks=len(src_ids), failed=failed)), flush=True)
                raise error

        _copy_backend.copy_blocks = copy_blocks
        _copy_backend._kvcached_copy_patch = True
        installed = True
    if installed:
        print('KVCACHED_NATIVE_CONNECTOR_IO_INSTALLED', flush=True)
    return installed


class NativeElasticWorker(NPUWorker):
    def init_device(self):
        if any(os.getenv(key, '0').lower() in ('true', '1')
               for key in ('ENABLE_KVCACHED', 'KVCACHED_AUTOPATCH')):
            raise ValueError("Native residency must not run with legacy kvcached autopatches")
        super().init_device()
        config = self.vllm_config
        if not self.use_v2_model_runner:
            raise ValueError("This adapter requires the native V2 allocation/view contract")
        # The native arena owns the KV physical pages through VMM, while sleep
        # mode offloads torch-allocated weights through CaMemAllocator. Both can
        # coexist only if the allocator never touches the VMM pages; that has to
        # be validated on hardware before the opt-in is used.
        self.native_allow_sleep = os.getenv('KVCACHED_NATIVE_ALLOW_SLEEP', '0') == '1'
        if config.model_config.enable_sleep_mode and not self.native_allow_sleep:
            raise ValueError(
                "Only one physical storage owner is permitted; disable sleep mode "
                "or set KVCACHED_NATIVE_ALLOW_SLEEP=1 after validating coexistence")
        self.native_allow_async = (
            os.getenv('KVCACHED_NATIVE_ALLOW_ASYNC_SCHEDULING', '0') == '1'
            and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1'
        )
        self.native_async_scheduling = bool(config.scheduler_config.async_scheduling)
        if self.native_async_scheduling and not self.native_allow_async:
            raise ValueError("Queued execution needs an ownership-delivery protocol; use synchronous scheduling")
        if (os.getenv('KVCACHED_NATIVE_PAGE_DENSITY') == '1'
                and os.getenv('KVCACHED_NATIVE_PAGE_LOCALITY') != '1'):
            raise ValueError('Page density requires physical-page locality')
        if (os.getenv('KVCACHED_NATIVE_REUSE_MAPPED_UNDER_PRESSURE') == '1'
                and os.getenv('KVCACHED_NATIVE_PAGE_LOCALITY') != '1'):
            raise ValueError('Mapped-page pressure reuse requires physical-page locality')
        if (os.getenv('KVCACHED_NATIVE_PAGE_LOCALITY') == '1'
                and os.getenv('KVCACHED_NATIVE_CAPACITY') == '1'):
            raise ValueError('Page locality requires elastic mode without capacity admission')
        if config.kv_transfer_config is not None:
            if os.getenv('KVCACHED_NATIVE_ALLOW_KV_CONNECTOR', '0') != '1':
                raise ValueError(
                    "Connector-owned transfers require additional completion owners")
            print('KVCACHED_NATIVE_KV_CONNECTOR_ALLOWED ' + json.dumps(dict(
                connector=getattr(config.kv_transfer_config, 'kv_connector', None))),
                flush=True)
            if os.getenv('KVCACHED_NATIVE_CONNECTOR_IO', '0') == '1':
                _install_connector_io_patches(self)
        for axis in ('pipeline_parallel_size', 'decode_context_parallel_size', 'prefill_context_parallel_size'):
            if getattr(config.parallel_config, axis, 1) != 1:
                raise ValueError(f"{axis} requires an additional distributed lifetime contract")
        self.native_arena = None
        self.native_owners = None
        # Pages saved by the opt-in KV offload; restored before wake resumes.
        self._kv_offload_saved = None
        self.native_epoch = 0
        self.native_capacity_enabled = os.getenv('KVCACHED_NATIVE_CAPACITY') == '1'
        if (self.native_capacity_enabled
                and os.getenv('KVCACHED_NATIVE_OWNERSHIP_DIFF') == '1'):
            raise ValueError('Ownership diff requires elastic mode without capacity admission')
        # Sparse physical mapping is a residency property, not an admission
        # property: an elastic deployment without the capacity protocol must
        # still be able to reserve the pool and map pages on demand.
        self.native_lazy_storage = os.getenv('KVCACHED_NATIVE_LAZY_STORAGE') == '1'
        self.native_elastic = self.native_capacity_enabled or self.native_lazy_storage
        # VMM page size. Every map/unmap/offload transaction costs milliseconds
        # per page, so the page size sets the offload throughput: a measured
        # 2 MiB page moves 2.1 GB/s, an 8 MiB page 28 GB/s. Release precision
        # equals one page (the pool is a single unified byte tensor).
        try:
            self.native_page_bytes = max(
                2, int(os.getenv('KVCACHED_NATIVE_PAGE_SIZE_MB', '2'))) << 20
        except ValueError:
            self.native_page_bytes = 2 << 20
        limit = os.getenv('KVCACHED_NATIVE_LIMIT_BYTES')
        prefix = os.getenv('KVCACHED_NATIVE_PREFIX_BLOCKS')
        self.native_budget = NativeBudgetState(NativeBudget(
            0, None if limit is None else int(limit), None if prefix is None else int(prefix)))
        self.native_capacity_ticket = 0
        self.native_spare_bytes = int(os.getenv('KVCACHED_NATIVE_SPARE_BYTES', '0'))
        if self.native_spare_bytes < 0:
            raise ValueError('KVCACHED_NATIVE_SPARE_BYTES must be nonnegative')
        # Speculative map-only pages for the next scheduling step. They are
        # protected from retirement until they are consumed or expire, and a
        # prefetch thread may touch them while the engine executes.
        self.native_prefetch_blocks = {}
        self.native_prefetch_ticket = 0
        self.native_prefetch_lock = threading.Lock()
        try:
            self.native_prefetch_bytes = max(0, int(os.getenv(
                'KVCACHED_NATIVE_PREFETCH_BYTES', str(512 << 20))))
        except ValueError:
            self.native_prefetch_bytes = 512 << 20
        try:
            self.native_prefetch_ttl_s = float(os.getenv(
                'KVCACHED_NATIVE_PREFETCH_TTL_S', '30') or 0)
        except ValueError:
            self.native_prefetch_ttl_s = 30.0
        if self.native_capacity_enabled:
            if (config.parallel_config.data_parallel_size != 1
                    or config.max_concurrent_batches != 1):
                raise ValueError('Capacity mode requires single-DP serialized execution')
            backend = config.parallel_config.distributed_executor_backend
            explicit = isinstance(backend, str) and backend.endswith(
                ('.NativeCapacityExecutor', '.NativeCapacityUniProcExecutor'))
            if not explicit:
                raise ValueError(
                    'Select the explicit NativeCapacityExecutor or '
                    'NativeCapacityUniProcExecutor for capacity mode')
        self.native_steps = 0
        self.native_mapped_revision = -1
        self._last_peer_poll = 0.0
        try:
            self._peer_poll_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_PEER_POLL_S', '0.25')))
        except ValueError:
            self._peer_poll_s = 0.25
        self.native_graph_replays = 0
        self.native_graph_captures = 0
        self.native_trace_residency = os.getenv('KVCACHED_TRACE_RESIDENCY') == '1'
        if self.native_trace_residency:
            from pathlib import Path
            directory = Path(os.getenv('KVCACHED_TRACE_DIR', '/tmp/kvcached-residency'))
            directory.mkdir(parents=True, exist_ok=True)
            self.native_trace_file = (directory / (
                f'dp{config.parallel_config.data_parallel_rank}-tp{self.rank}-{os.getpid()}.txt'
            )).open('a')
        if os.getenv('KVCACHED_TRACE_GRAPHS') == '1':
            # Validation instrumentation only; count real native API calls,
            # not configuration flags. Compare before/after-request counters
            # to separate startup warmups from serving replays.
            for method, counter in (('replay', 'native_graph_replays'),
                                    ('__init__', 'native_graph_captures')):
                original = getattr(torch.npu.NPUGraph, method)

                def traced(graph, *args, _original=original, _counter=counter, **kwargs):
                    result = _original(graph, *args, **kwargs)
                    setattr(self, _counter, getattr(self, _counter) + 1)
                    return result

                setattr(torch.npu.NPUGraph, method, traced)

    def _offload_scope(self):
        """Pages eviction cannot free: the blocks held by live requests."""
        if os.getenv('KVCACHED_NATIVE_OFFLOAD_KV_SCOPE', 'active') == 'all':
            # Validation/debug: swap the whole mapped set, including the
            # prefixes a paused engine would otherwise resume with.
            return None
        owners = getattr(self.native_owners, '_owners', None)
        if not isinstance(owners, dict):
            return None
        blocks = owners.get('requests')
        if not blocks:
            return {}
        try:
            return self.native_owners.layout.pages_for(list(blocks))
        except Exception as error:  # noqa: BLE001
            print('KVCACHED_KV_OFFLOAD_SCOPE_FAILED '
                  + repr(error)[:120], flush=True)
            return None

    def load_model(self, *args, **kwargs):
        model = super().load_model(*args, **kwargs)
        if model is None:
            # NPUWorker.load_model() stores the module on the runner.
            model = getattr(getattr(self, 'model_runner', None), 'model', None)
        # M0 of the weight-streaming plan: keep the vision tower (and optional
        # first layers) resident across sleep instead of restoring all weights.
        if (model is not None
                and os.getenv('KVCACHED_VLM_PERSIST_WEIGHTS') == '1'):
            try:
                self._tag_persistent_weights(model)
            except Exception as error:  # noqa: BLE001
                print('KVCACHED_PERSIST_TAG_FAILED ' + repr(error)[:160],
                      flush=True)
        self._stream_plan = None
        if (model is not None
                and os.getenv('KVCACHED_VLM_STREAM_WAKE') == '1'
                and os.getenv('KVCACHED_NATIVE_ROLE') == 'vlm'):
            try:
                from vllm_ascend.device_allocator.camem import CaMemAllocator
                from kvcached.integration.vllm import vlm_stream_wake
                self._stream_plan = vlm_stream_wake.attach(
                    self, model, CaMemAllocator.get_instance())
            except Exception as error:  # noqa: BLE001
                print('KVCACHED_STREAM_ATTACH_FAILED ' + repr(error)[:160],
                      flush=True)
        return model

    def _tag_persistent_weights(self, model):
        """Retag selected weight allocations as vLLM sleep-persistent.

        CAMem neither offloads nor unmaps ``sleep_persistent`` allocations, so
        the tagged tensors stay on the device through sleep and are skipped by
        the wake restore. This is a tag change only: no reload, no copy.
        """
        import re
        from vllm_ascend.device_allocator.camem import CaMemAllocator
        try:
            layers = int(os.getenv('KVCACHED_VLM_PERSIST_LAYERS', '0'))
        except ValueError:
            layers = 0
        visual = os.getenv('KVCACHED_VLM_PERSIST_VISUAL', '1') == '1'
        if layers <= 0 and not visual:
            return
        pattern = re.compile(r'layers\.(\d+)\.')
        # embed_tokens runs before any layer hook can fire and lm_head runs
        # after the last chunk, so keep them resident: they are small and
        # racing them against the async copies would fault the first step.
        resident = (('embed_tokens', 'lm_head', 'final_norm')
                    if os.getenv('KVCACHED_VLM_PERSIST_EXTRA') == '1'
                    else ())
        selected = []
        for name, tensor in (list(model.named_parameters())
                             + list(model.named_buffers())):
            parts = name.split('.')
            is_visual = visual and 'visual' in parts
            is_resident = any(token in name for token in resident)
            match = pattern.search(name)
            if (is_visual or is_resident
                    or (layers > 0 and match
                        and int(match.group(1)) < layers)):
                selected.append(tensor)
        if not selected:
            return
        allocator = CaMemAllocator.get_instance()
        ranges = sorted(
            (int(t.data_ptr()),
             int(t.data_ptr()) + int(t.numel()) * int(t.element_size()))
            for t in selected)
        tagged = 0
        for ptr, data in allocator.pointer_to_data.items():
            if any(lo <= ptr < hi for lo, hi in ranges):
                data.tag = CaMemAllocator.sleep_persistent_tag
                tagged += 1
        print('KVCACHED_PERSIST_TAG ' + json.dumps(dict(
            allocations=tagged, tensors=len(selected), visual=visual,
            layers=layers)), flush=True)

    def sleep(self, level: int = 1) -> None:
        """Offload weights through vLLM, then optionally swap the KV to host.

        The arena owns the KV pages, so vLLM's sleep never releases them; the
        opt-in hook copies the live-request pages (after the shrink evicted
        cold prefixes) to pinned host memory and unmaps them, which lets a
        peer reuse that memory without losing resumable state. Pair with
        KVCACHED_NATIVE_KEEP_PREFIX_ON_SLEEP so block hashes survive.
        """
        plan = getattr(self, '_stream_plan', None)
        if plan is not None and plan.active:
            # A sleep must not race an unfinished async wake.
            plan.wait_all()
        if plan is not None:
            # Unmapping weights needs every queued kernel to have finished.
            torch.npu.synchronize()
        super().sleep(level)
        self._kv_offload_saved = None
        if (os.getenv('KVCACHED_NATIVE_OFFLOAD_KV_ON_SLEEP') == '1'
                and self.native_arena is not None):
            try:
                budget = int(os.getenv(
                    'KVCACHED_NATIVE_OFFLOAD_HOST_BUDGET_BYTES',
                    str(16 << 30)))
            except ValueError:
                budget = 16 << 30
            scope = self._offload_scope()
            saved = self.native_arena.offload_pages(pages=scope,
                                                    budget_bytes=budget)
            if saved is None:
                print('KVCACHED_KV_OFFLOAD_SKIPPED '
                      + json.dumps(dict(reason='host-budget',
                                        budget=budget)), flush=True)
                return
            self._kv_offload_saved = saved
            pages = sum(len(item[0]) for item in saved.values()) if saved else 0
            size = (sum(int(host.numel()) for _pages, host in saved.values())
                    if saved else 0)
            print('KVCACHED_KV_OFFLOAD ' + json.dumps(
                dict(level=level, pages=pages, bytes=size,
                     host_budget=budget)), flush=True)

    def _remaining_wake_tags(self, tags):
        """Tags the async plan did not handle and the allocator still must."""
        try:
            from vllm_ascend.device_allocator.camem import CaMemAllocator
            present = {getattr(data, 'tag', None)
                       for data in CaMemAllocator.get_instance()
                       .pointer_to_data.values()}
        except Exception:  # noqa: BLE001
            present = set()
        present.discard('weights')
        present.discard('sleep_persistent')
        present.discard(None)
        if tags is not None:
            present &= set(tags)
        return sorted(present)

    def wake_up(self, tags=None) -> None:
        saved = getattr(self, '_kv_offload_saved', None)
        if saved:
            restored = self.native_arena.restore_pages(saved)
            self._kv_offload_saved = None
            print('KVCACHED_KV_RESTORE ' + json.dumps(
                dict(bytes=restored)), flush=True)
        # Chunked async wake: map and launch every chunk's H2D copy, then
        # return. The engine resumes scheduling and the layer hooks wait on
        # the chunk events as the prefill reaches them.
        plan = getattr(self, '_stream_plan', None)
        if (plan is not None and (tags is None or 'weights' in tags)
                and plan.launch()):
            # The plan restores the weight pages only. The KV cache was
            # unmapped by sleep too; without its wake the next sleep would
            # unmap pages the allocator believes are still mapped (507899).
            remaining = self._remaining_wake_tags(tags)
            if remaining:
                super().wake_up(tags=remaining)
            else:
                self.synchronize_device()
            return
        super().wake_up(tags)

    def initialize_from_config(self, kv_cache_config):
        from kvcached import vmm_ops
        from vllm_ascend.worker.v2 import attn_utils

        if self.native_arena is not None:
            raise RuntimeError("Persistent elastic cache cannot be initialized twice")
        # Profiling populated PyTorch's caching allocator. Native KV tensors
        # could reuse its free arenas, whereas a separate VMM allocator cannot.
        # Return only unused allocator storage before sizing the VMM budget;
        # keep this startup transfer distinct from later KV reclamation.
        torch.npu.synchronize()
        before = dict(zip(('free', 'total'), torch.npu.mem_get_info()))
        before.update(allocated=torch.npu.memory_allocated(),
                      reserved=torch.npu.memory_reserved())
        torch.npu.empty_cache()
        after = dict(zip(('free', 'total'), torch.npu.mem_get_info()))
        after.update(allocated=torch.npu.memory_allocated(),
                     reserved=torch.npu.memory_reserved())
        print('KVCACHED_NATIVE_ALLOCATOR_HANDOFF ' + json.dumps(
            dict(rank=self.rank, before=before, after=after)), flush=True)
        # Footprint that is not KV (weights, workspaces): the budget-derived
        # running limit needs it to bound active KV on the whole device.
        native_gate.set_non_kv_bytes(
            int(after['total'] - after['free']))
        arena = NativeStorageArena(self.device, vmm_ops, self._residency_fence,
                                   page_bytes=self.native_page_bytes,
                                   lazy=self.native_elastic)
        if (self.native_elastic
                and os.getenv('KVCACHED_STORAGE_PAGE_POLICY', '0') == '1'):
            # Page sizes must be planned before allocation: at allocate() time
            # only the byte size is known, not the layout or the block stride.
            from kvcached.integration.vllm.native_storage import (
                plan_storage_page_sizes)
            # The mapping granularity is the configured native page size; the
            # allocator query is unavailable until KV tensors are created.
            plan = plan_storage_page_sizes(
                kv_cache_config,
                int(self.native_page_bytes),
                target_model_bytes=int(os.getenv(
                    'KVCACHED_STORAGE_PAGE_TARGET_MB', '192')) << 20,
                cap_bytes=int(os.getenv(
                    'KVCACHED_STORAGE_PAGE_CAP_MB', '32')) << 20)
            arena.set_page_policy(plan['pages'])
            print('KVCACHED_STORAGE_POLICY ' + json.dumps(plan), flush=True)
        allocate = attn_utils._allocate_kv_cache
        reshape = attn_utils._reshape_kv_cache_v2
        allocations = 0

        @wraps(allocate)
        def allocate_native(*args, **kwargs):
            nonlocal allocations
            allocations += 1
            if allocations != 1:
                raise RuntimeError("Expected one persistent native allocation phase")
            with NativeByteAllocation(arena):
                return allocate(*args, **kwargs)

        @wraps(reshape)
        def reshape_native(*args, **kwargs):
            with NativeMetadataViews(arena) if arena.lazy else nullcontext():
                views = reshape(*args, **kwargs)
            config = kwargs.get('kv_cache_config')
            if config is None:
                raise ValueError("Native reshape did not supply its cache configuration")
            self.native_owners = ResidencyOwners(arena.layout(config, views))
            # Null/padding slots can be accessed by empty DP batches and graphs.
            self.native_owners.replace({'null': [(group, 0)
                                        for group in self.native_owners.layout.groups]})
            # Native initialization may bind/inspect null cache data after
            # reshape. Only materialize the validated null views at this point.
            arena.ensure(self.native_owners.required_pages())
            return views

        # Worker initialization is serialized. Limit hook lifetime to the one
        # persistent phase; profiling/capture's temporary caches remain native.
        self.native_arena = arena
        prepare_dummy = self.model_runner.prepare_dummy_attn

        @wraps(prepare_dummy)
        def prepare_owned_dummy(input_batch, *args, **kwargs):
            # Idle DP ranks also execute forwards. Native preparation may write
            # state slots before launching attention, so backing is needed here,
            # not only when a real request enters the scheduler's block table.
            self._trace_residency('dummy-prepare', num_requests=input_batch.num_reqs)
            if self.native_owners is None:
                raise RuntimeError('Dummy cache access preceded validated native layout')
            blocks = dummy_state_owners(self.native_owners.layout.block_counts,
                                        input_batch.num_reqs)
            self.native_owners.replace({'runtime-dummy': blocks})
            self.native_arena.ensure(self.native_owners.required_pages())
            self._trace_residency('dummy-backed')
            result = prepare_dummy(input_batch, *args, **kwargs)
            self._trace_residency('dummy-ready')
            return result

        if self.native_capacity_enabled:
            self.model_runner.prepare_dummy_attn = prepare_owned_dummy
        attn_utils._allocate_kv_cache = allocate_native
        attn_utils._reshape_kv_cache_v2 = reshape_native
        try:
            super().initialize_from_config(kv_cache_config)
        finally:
            attn_utils._allocate_kv_cache = allocate
            attn_utils._reshape_kv_cache_v2 = reshape
        if allocations != 1 or not arena.raw or self.native_owners is None:
            raise RuntimeError("Native storage hook did not materialize a validated layout")
        if (not self.native_capacity_enabled
                and os.getenv('KVCACHED_NATIVE_GATE', '0') == '1'):
            # Elastic gate: the scheduler owns idle-point retirement and the
            # admission preflight, the worker only maps what a step requires.
            # Register only after reshape published the owner table: an earlier
            # registration captures None and turns idle retirement into a
            # silent no-op that still reports success.
            native_gate.install(arena, self.native_owners)
        self.model_runner.prepare_dummy_attn = prepare_owned_dummy
        torch.npu.synchronize()
        print('KVCACHED_GENERIC_LAYOUT ' + json.dumps(self._native_status()), flush=True)

    def compile_or_warm_up_model(self):
        if not self.native_capacity_enabled:
            result = super().compile_or_warm_up_model()
            if self.native_arena is None:
                return result
            # Warmup and graph capture map a dummy batch. Capacity mode retires
            # those pages below; elastic mode must do the same or the resident
            # dummy pages starve a second engine on the same card. A fixed pool
            # is fully mapped by construction and keeps its backing.
            if self.native_elastic:
                # Keep null/padding (block 0) backed after warmup. With
                # KVCACHED_ZERO_BACKFILL=0 the range starts unmapped, so
                # retiring every page would leave the null block pointing at
                # a hole; the owners table is the single source of truth.
                required = (
                    self.native_owners.required_pages()
                    if self.native_owners is not None else
                    {key: set()
                     for key in self.native_arena.residency.storages})
                self.native_arena.transition(required)
            # Profiling also leaves allocator-cached blocks. Return them before
            # the second engine measures its own pool; nothing is running yet.
            try:
                torch.npu.empty_cache()
            except Exception:
                pass
            free, _ = torch.npu.mem_get_info()
            print('KVCACHED_NATIVE_STARTUP_RECLAIM ' + json.dumps(dict(
                rank=self.rank,
                mapped_bytes=self.native_arena.residency.status()['mapped_bytes'],
                device_free_bytes=int(free))), flush=True)
            return result
        # Capture must not grow storage while recording a graph. The native
        # MRV2 dummy contract uses null and state slots 1..max_num_reqs; back
        # them before entering warmup/capture, independently of virtual size.
        owners = dummy_state_owners(self.native_owners.layout.block_counts,
                                    self.model_runner.max_num_reqs)
        self.native_owners.replace({'startup-dummy': owners})
        self.native_arena.ensure(self.native_owners.required_pages())
        result = super().compile_or_warm_up_model()
        self._residency_fence()
        self.native_owners.replace({'startup-dummy': (), 'runtime-dummy': ()})
        self.native_arena.transition(self.native_owners.required_pages())
        return result

    def execute_model(self, scheduler_output):
        return self._call_traced('execute', self._execute_with_residency, scheduler_output)

    def execute_dummy_batch(self):
        # Idle DP participation bypasses execute_model at the worker boundary.
        return self._call_traced('dummy-batch', super().execute_dummy_batch)

    def sample_tokens(self, grammar_output):
        # Native sampling may also launch speculative forwards/collectives.
        result = self._call_traced('sample', super().sample_tokens, grammar_output)
        if (getattr(self, 'native_async_scheduling', False)
                and getattr(self, 'native_owners', None) is not None
                and self.native_owners._executions):
            self.native_owners.collect_completed()
        return result

    def _create_execution_fence(self):
        event = torch.npu.Event()
        event.record()
        return event.query

    def _record_async_execution(self, epoch):
        # Blocks that stay in a PROTECTED_OWNER (requests/runtime-dummy) are
        # already fenced by that owner. Registering them again would bump
        # owners.revision on every step and invalidate the incremental
        # required_pages() fast path, forcing a full residency rebuild on
        # every decode step. Only ownership *drops* need an execution fence;
        # they are handled at the delta boundary in _execute_with_residency.
        return

    def _call_traced(self, phase, function, *args):
        # Opt-in diagnostics distinguish a CPU-side residency fence from a
        # native collective stall. They must not change the execution policy.
        self._trace_residency(phase + '-call')
        if self.native_trace_residency:
            import faulthandler
            faulthandler.dump_traceback_later(45, repeat=False, file=self.native_trace_file)
        try:
            return function(*args)
        finally:
            if self.native_trace_residency:
                faulthandler.cancel_dump_traceback_later()
            self._trace_residency(phase + '-finished')

    def _trace_residency(self, phase, **extra):
        if self.native_trace_residency:
            print('KVCACHED_RESIDENCY_TRACE ' + json.dumps(dict(
                phase=phase, timestamp=time.time(), rank=self.rank,
                dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
                pid=os.getpid(), epoch=self.native_epoch, **extra)), flush=True)

    def _residency_fence(self):
        self._trace_residency('fence-enter')
        torch.npu.synchronize()
        self._trace_residency('fence-complete')

    def _execute_with_residency(self, scheduler_output):
        import time as _time
        _stats_t0 = _time.perf_counter()
        self._trace_residency('step-enter',
                              scheduled_tokens=scheduler_output.total_num_scheduled_tokens)
        # The ownership apply below may retire pages (ensure/transition). A
        # host-L2 D2H still reading those pages would corrupt the device queue.
        flush_l2 = getattr(self, '_flush_host_l2', None)
        if flush_l2 is not None:
            flush_l2()
        if self.native_arena is None:
            raise RuntimeError("Native residency is not initialized")
        if getattr(getattr(self.native_arena, 'residency', None), 'poisoned', False):
            raise RuntimeError('Native residency is poisoned; worker restart required')
        if (getattr(self, 'native_async_scheduling', False)
                and self.native_owners._executions):
            self.native_owners.collect_completed()
        snapshot = getattr(scheduler_output, 'kvcached_ownership', None)
        layout = self.native_owners.layout
        if (snapshot is None or type(snapshot.version) is not int
                or snapshot.version not in (1, 2)):
            raise ValueError("Missing native ownership: select NativeResidencyScheduler and check executor transport")
        if (any(type(value) is not int for value in
                (snapshot.epoch, snapshot.num_groups, snapshot.num_blocks))
                or snapshot.epoch != self.native_epoch + 1 or snapshot.num_groups != len(layout.groups)
                or set(layout.block_counts.values()) != {snapshot.num_blocks}):
            raise ValueError("Native ownership epoch or layout identity changed")
        if snapshot.version == 1:
            self.native_owners.replace({**snapshot.owners, 'runtime-dummy': (), 'admission': ()})
        else:
            if (self.native_epoch == 0 or self.native_capacity_enabled
                    or type(snapshot.base_epoch) is not int
                    or snapshot.base_epoch != self.native_epoch):
                raise ValueError('Native ownership delta base epoch or mode changed')
            if ({'runtime-dummy', 'admission'}
                    & (snapshot.added.keys() | snapshot.removed.keys())):
                raise ValueError('Wire delta cannot change worker-local owners')
            removed = dict(snapshot.removed)
            for key in ('runtime-dummy', 'admission'):
                held = self.native_owners._owners.get(key)
                if held:
                    removed[key] = held
            self.native_owners.apply_delta(snapshot.added, removed)
            if getattr(self, 'native_async_scheduling', False):
                # One batch may still be executing while the scheduler runs the
                # next step, so a block dropped from a protected owner must stay
                # mapped until that execution observes the fence. Protect only
                # the dropped blocks; nothing else is needed on a quiet step.
                dropped = set()
                for owner, pairs in removed.items():
                    if owner in self.native_owners.PROTECTED_OWNERS:
                        dropped.update(pairs)
                if dropped:
                    identity = 'async-drop-%d' % int(snapshot.epoch)
                    if identity not in self.native_owners._executions:
                        self.native_owners.begin_execution(
                            identity, tuple(dropped),
                            self._create_execution_fence())
            if os.getenv('KVCACHED_NATIVE_CONNECTOR_IO', '0') == '1':
                fence = set()
                for pairs in removed.values():
                    fence.update(pairs)
                if fence:
                    try:
                        hold = max(1, int(os.getenv(
                            'KVCACHED_NATIVE_CONNECTOR_FENCE_EPOCHS',
                            '1024')))
                    except ValueError:
                        hold = 1024
                    identity = 'connector-fence-%d' % int(snapshot.epoch)
                    if identity not in self.native_owners._executions:
                        base = int(snapshot.epoch)
                        self.native_owners.begin_execution(
                            identity, tuple(fence),
                            lambda b=base, n=hold: self.native_epoch >= b + n)
                self.native_owners.collect_completed()
        rebuild = (self.native_mapped_revision != self.native_owners.revision
                   or getattr(snapshot, 'hashes', None))
        rebuild_steps = getattr(self, '_residency_rebuild_steps', 0)
        fast_steps = getattr(self, '_residency_fast_steps', 0)
        if rebuild:
            rebuild_steps += 1
        else:
            fast_steps += 1
        self._residency_rebuild_steps = rebuild_steps
        self._residency_fast_steps = fast_steps
        total_steps = rebuild_steps + fast_steps
        step_tokens = int(scheduler_output.total_num_scheduled_tokens or 0)
        self._residency_sched_tokens = (
            getattr(self, '_residency_sched_tokens', 0) + step_tokens)
        if not step_tokens:
            self._residency_empty_steps = (
                getattr(self, '_residency_empty_steps', 0) + 1)
        if rebuild:
            rebuild_t0 = _time.perf_counter()
            required = self.native_owners.required_pages()
            self._trace_residency('ensure-enter')
            if native_gate.installed() and self.native_elastic:
                poll_interval = getattr(self, '_peer_poll_s', 0.25)
                last_poll = getattr(self, '_last_peer_poll', 0.0)
                now_poll = time.monotonic()
                if (poll_interval <= 0 or last_poll == 0.0
                        or (now_poll - last_poll) >= poll_interval):
                    self._last_peer_poll = now_poll
                    if native_gate.peer_release_pending():
                        # The other engine on this device cannot map because our
                        # unowned pages still hold it. Retire them at this step
                        # boundary; the fence is paid once, not per token.
                        try:
                            released = self.native_arena.transition(required)
                            print('KVCACHED_NATIVE_PEER_RELEASE ' + json.dumps(dict(
                                rank=self.rank,
                                reclaimed_bytes=int(released.get('reclaimed_bytes', 0)))),
                                flush=True)
                        except Exception as error:
                            print('KVCACHED_NATIVE_PEER_RELEASE_FAILED '
                                  + repr(error)[:160], flush=True)
            if self.native_capacity_enabled:
                # Admission has already materialized all candidate components
                # on every TP rank. Do not attempt uncoordinated late growth.
                if any(not required[key] <= self.native_arena.residency.mapped[key]
                       for key in required):
                    raise RuntimeError('Execution requires pages absent from native admission')
            if self.native_elastic:
                # Admission materialized every required page on every rank, so
                # a quiet step needs no transition at all: reclaiming here only
                # unmaps the candidates the next admission maps again. Under
                # shared-budget pressure, though, the peer engine needs those
                # pages back, so release them exactly as the base protocol did.
                self._elastic_residency(required, snapshot)
                self._trace_residency('reclaim-complete')
            else:
                self.native_arena.ensure(required)
            self._trace_residency('ensure-complete')
            self.native_mapped_revision = self.native_owners.revision
            self._residency_rebuild_s = (
                getattr(self, '_residency_rebuild_s', 0.0)
                + (_time.perf_counter() - rebuild_t0))
        if total_steps % 2048 == 0:
            rebuild_ms = round(getattr(self, '_residency_rebuild_s', 0.0) * 1000.0, 2)
            print('KVCACHED_RESIDENCY_STATS ' + json.dumps(dict(
                steps=total_steps,
                rebuild=self._residency_rebuild_steps,
                fast=self._residency_fast_steps,
                rebuild_ms=rebuild_ms,
                avg_rebuild_ms=(round(rebuild_ms / self._residency_rebuild_steps, 3)
                                if self._residency_rebuild_steps else 0.0),
                executions=len(self.native_owners._executions),
                revision=self.native_owners.revision,
                sched_tokens=getattr(self, '_residency_sched_tokens', 0),
                empty_steps=getattr(self, '_residency_empty_steps', 0),
                avg_tokens_per_step=round(
                    getattr(self, '_residency_sched_tokens', 0)
                    / max(1, total_steps), 1),
                avg_pre_ms=round(getattr(self, '_residency_pre_s', 0.0)
                                 * 1000.0 / max(1, total_steps), 3),
                avg_super_ms=round(getattr(self, '_super_exec_s', 0.0)
                                   * 1000.0 / max(1, total_steps), 3),
                us_per_token=round(
                    (getattr(self, '_residency_pre_s', 0.0)
                     + getattr(self, '_super_exec_s', 0.0)) * 1e6
                    / max(1, getattr(self, '_residency_sched_tokens', 0)), 2))),
                flush=True)
        if self.native_elastic:
            # Refresh SHM telemetry on the 0.25s throttle even during quiet
            # decode stretches that skip `if rebuild:`, so the scheduler's
            # SHM read never expires and falls back to a blocking status RPC.
            maybe_pub = getattr(self, '_maybe_publish_gate_shm', None)
            if maybe_pub is not None:
                maybe_pub()
        self.native_epoch = snapshot.epoch
        self.native_steps += 1
        if scheduler_output.total_num_scheduled_tokens:
            note_activity = getattr(self.native_arena, 'note_activity', None)
            if note_activity is not None:
                note_activity()
        self._trace_residency('native-execute-enter')
        _pre_s = _time.perf_counter() - _stats_t0
        _super_t0 = _time.perf_counter()
        result = super().execute_model(scheduler_output)
        self._residency_pre_s = getattr(
            self, '_residency_pre_s', 0.0) + _pre_s
        self._super_exec_s = getattr(
            self, '_super_exec_s', 0.0) + (_time.perf_counter() - _super_t0)
        if (getattr(self, 'native_async_scheduling', False)
                and scheduler_output.total_num_scheduled_tokens):
            self._record_async_execution(snapshot.epoch)
        self._trace_residency('native-execute-return')
        return result

    def _live_prefetch(self, now=None):
        """Pages held by unexpired speculative blocks, plus their pairs."""
        registry = getattr(self, 'native_prefetch_blocks', None)
        if not registry:
            return (), {}
        now = time.monotonic() if now is None else now
        with self.native_prefetch_lock:
            expired = [block for block, deadline in registry.items()
                       if deadline <= now]
            for block in expired:
                registry.pop(block, None)
            blocks = tuple(registry)
        if not blocks:
            return (), {}
        layout = self.native_owners.layout
        pairs = tuple((group, block) for group in layout.groups for block in blocks)
        return pairs, layout.pages_for(pairs)

    def kvcached_native_layout(self):
        if self.native_owners is None:
            raise ValueError('Native layout is not initialized')
        return dict(version=1, rank=self.rank, **self.native_owners.layout.describe())

    def kvcached_native_ownership_summary(self):
        """Read-only diagnostic; not called on the ordinary execution path."""
        owners = self.native_owners
        if owners is None:
            raise ValueError('Native owners are not initialized')
        def page_bytes(blocks):
            return sum(len(offsets) * owners.layout.storages[key].page_bytes
                       for key, offsets in owners.layout.pages_for(blocks).items())
        kinds = {kind: dict(block_pairs=len(blocks),
                           physical_bytes=None if kind == 'prefix' else page_bytes(blocks))
                 for kind, blocks in owners._owners.items()}
        prefix = owners._owners.get('prefix', ())
        active = owners.required_pages_excluding(prefix)
        return dict(rank=self.rank, epoch=self.native_epoch, kinds=kinds,
                    active_physical_bytes=sum(len(pages) * owners.layout.storages[key].page_bytes
                                              for key, pages in active.items()))

    def kvcached_native_prefetch(self, candidate_ids, budget, ticket):
        """Map predicted candidates ahead of the next step; never initialized.

        Runs on the admission's prefetch thread while the engine executes the
        previous step. Mapping only, so it issues no device fence and no
        retirement; failures are reported and dropped, never fatal.
        """
        response = dict(rank=self.rank, ticket=ticket, ok=False)
        if not self.native_capacity_enabled or self.native_arena is None:
            response['skipped'] = 'disabled'
            return response
        if self.native_prefetch_bytes <= 0 or self.native_prefetch_ttl_s <= 0:
            response['skipped'] = 'off'
            return response
        try:
            if type(ticket) is not int or ticket <= self.native_prefetch_ticket:
                raise ValueError('Stale native prefetch ticket')
            self.native_prefetch_ticket = ticket
            if budget['revision'] != self.native_budget.budget.revision:
                response['skipped'] = 'stale_budget'
                return response
            layout = self.native_owners.layout
            limit = min(layout.block_counts.values())
            blocks = sorted({int(block) for block in candidate_ids
                             if 0 <= int(block) < limit})
            if not blocks:
                response['skipped'] = 'empty'
                return response
            pairs = tuple((group, block) for group in layout.groups
                          for block in blocks)
            pages = layout.pages_for(pairs)
            storage = self.native_arena.residency.storages
            size = sum(len(offsets) * storage[key].page_bytes
                       for key, offsets in pages.items())
            response['bytes'] = size
            if size <= 0 or size > self.native_prefetch_bytes:
                response['skipped'] = 'bytes'
                return response
            mapped = self.native_arena.prefetch(pages)
            deadline = time.monotonic() + self.native_prefetch_ttl_s
            with self.native_prefetch_lock:
                for block in blocks:
                    self.native_prefetch_blocks[block] = deadline
            response.update(ok=True, mapped_bytes=mapped, blocks=len(blocks))
            return response
        except Exception as error:  # prefetch is best-effort
            response['error'] = repr(error)[:160]
            return response

    def _transition_native(self, required, snapshot, *, release_spares=False):
        reserve = getattr(self, 'native_spare_bytes', 0)
        _, keep = self._live_prefetch()
        if (self.native_capacity_enabled and reserve and not release_spares
                and snapshot.owners.get('requests')):
            return self.native_arena.transition(required, spare_bytes=reserve,
                limit_bytes=self.native_budget.budget.limit_bytes, keep=keep)
        # Idle engines, explicit budget changes and partial-grant rollback
        # must converge without another request or an expiry timer.
        return self.native_arena.transition(required, keep=keep)

    def _elastic_residency(self, required, snapshot):
        """Back an elastic step, surviving a peer-held shared budget.

        Without the capacity protocol nothing retries a physical rejection, so
        a peer holding the ledger would kill the engine. Reclaim our own
        unowned pages and wait briefly for the peer's release instead.
        """
        if native_gate.installed():
            # Zero-growth decode fast path: if every required page is already
            # mapped and initialized and no host-backed blocks need restore,
            # skip mem_get_info() and handoff file polls on the critical step path.
            residency = getattr(self.native_arena, 'residency', None)
            if (residency is not None
                    and not getattr(residency, 'poisoned', False)):
                needs_map = any(
                    key not in residency.mapped
                    or (pages - residency.mapped[key])
                    or (pages & residency.uninitialized[key])
                    for key, pages in required.items()
                )
                hashes = getattr(snapshot, 'hashes', None)
                if not needs_map and not hashes:
                    maybe_pub = getattr(self, '_maybe_publish_gate_shm', None)
                    if maybe_pub is not None:
                        maybe_pub()
                    return 0
            # Gated elastic mode never fences here: growth maps the pages this
            # step requires, retirement happens at the scheduler's idle points.
            wait_s = float(os.getenv('KVCACHED_NATIVE_ENSURE_WAIT_S', '60'))
            deadline = time.monotonic() + max(0.0, wait_s)
            # KV is not the only device consumer: the model forward allocates
            # workspaces through torch, and with 210 MiB free a 190 MiB
            # workspace killed the engine. Keep a floor the KV ledger may not
            # take; waiting here lets the peer sleep instead of dying later.
            try:
                floor = max(0, int(os.getenv(
                    'KVCACHED_NATIVE_TORCH_FLOOR_BYTES', str(1536 << 20))))
            except ValueError:
                floor = 1536 << 20
            reclaimed = False
            last_peer_request = 0.0
            while True:
                # The peer is restoring its weights on this device. The shrink
                # ACK promised it the room; growing now would take it back.
                # The hold covers the gap between writing the ACK and the
                # controller opening its wake window: without it the engine
                # resumed growth at once and starved the peer's restore.
                while ((native_gate.wake_in_progress()
                        or native_gate.shrink_hold())
                       and time.monotonic() < deadline):
                    time.sleep(0.02)
                if floor and required:
                    try:
                        growth = 0
                        if residency is not None:
                            for key, pages in required.items():
                                missing = pages - residency.mapped[key]
                                if missing:
                                    growth += (len(missing)
                                               * int(residency.storages[key].page_bytes))
                        # A zero-growth step cannot be helped by asking the
                        # peer for room; waiting only stalls a live decode.
                        # Keep an absolute guard for torch itself.
                        try:
                            critical = int(os.getenv(
                                'KVCACHED_NATIVE_TORCH_FLOOR_MIN_BYTES',
                                str(512 << 20)))
                        except ValueError:
                            critical = 512 << 20
                        now_mem = time.monotonic()
                        cached_free = getattr(self, '_cached_free_bytes', None)
                        cached_ts = getattr(self, '_cached_free_ts', 0.0)
                        if (not reclaimed and cached_free is not None
                                and (now_mem - cached_ts) < 0.25
                                and int(cached_free) - growth >= floor * 2
                                and int(cached_free) >= critical * 2):
                            free_now = int(cached_free)
                        else:
                            import torch
                            free_now, _total = torch.npu.mem_get_info()
                            self._cached_free_bytes = int(free_now)
                            self._cached_free_ts = now_mem
                        short = ((growth > 0
                                  and int(free_now) - growth < floor)
                                 or int(free_now) < critical)
                    except Exception:  # noqa: BLE001
                        short = False
                    if short:
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                'capacity_exhausted: torch headroom floor '
                                '(required=%d free=%d floor=%d)'
                                % (growth, int(free_now), floor))
                        if not reclaimed:
                            reclaimed = True
                            native_gate.request_peer_release(
                                reason='torch-floor')
                            last_peer_request = time.monotonic()
                            try:
                                self.native_arena.transition(required)
                            except Exception:
                                pass
                        elif time.monotonic() - last_peer_request >= 1.0:
                            native_gate.request_peer_release(reason='torch-floor')
                            last_peer_request = time.monotonic()
                        time.sleep(0.2)
                        continue
                try:
                    grown = self.native_arena.ensure(required)
                    # A prefix that was swapped to host comes back before this
                    # step reads it; stale copies are dropped by hash.
                    hashes = getattr(snapshot, 'hashes', None)
                    if hashes:
                        result = native_gate.restore_offloaded_result(hashes)
                        if result['failed_blocks']:
                            raise RuntimeError(
                                'kvcached_restore_failed: blocks=%s errors=%s'
                                % (sorted(result['failed_blocks']),
                                   result['failed_blocks']))
                    if reclaimed:
                        native_gate.clear_peer_release()
                    return grown
                except (MemoryError, RuntimeError) as error:
                    if (not is_capacity_rejection(error)
                            or time.monotonic() >= deadline):
                        raise
                    if (getattr(self, 'native_async_scheduling', False)
                            and getattr(self, 'native_owners', None) is not None
                            and self.native_owners._executions):
                        # Drain completed/in-flight async-drop fences so pages
                        # from the previous batch can be retired immediately.
                        fence = getattr(self, '_residency_fence', None)
                        if fence is not None:
                            try:
                                fence()
                            except Exception:  # noqa: BLE001
                                pass
                        if self.native_owners.collect_completed():
                            required = self.native_owners.required_pages()
                    if not reclaimed:
                        # The scheduler evicts cold prefixes under pressure;
                        # their pages are still mapped. One synchronous
                        # transition turns that eviction into real capacity,
                        # and the handoff file asks the peer to do the same.
                        reclaimed = True
                        native_gate.request_peer_release(reason='elastic-ensure')
                        last_peer_request = time.monotonic()
                        try:
                            self.native_arena.transition(required)
                        except Exception:
                            pass
                        continue
                    if time.monotonic() - last_peer_request >= 1.0:
                        # Another rank may have consumed the shared handoff;
                        # keep advertising our outstanding physical shortfall.
                        native_gate.request_peer_release(reason='elastic-ensure')
                        last_peer_request = time.monotonic()
                    time.sleep(0.2)
        try:
            if self._budget_pressure():
                result = self._transition_native(required, snapshot)
            else:
                # Quiet step: map only and leave retirement to the idle reclaimer.
                # Without admission the execution owner set is the only retirement
                # target there is, so it must be published every step; a stale
                # target lets the reclaimer unmap pages a running request still
                # uses, which faults the device. With admission, its candidate set
                # stays authoritative and execution must not shrink it.
                result = self.native_arena.grow(
                    required, publish=not self.native_capacity_enabled)
            maybe_pub = getattr(self, '_maybe_publish_gate_shm', None)
            if maybe_pub is not None:
                maybe_pub()
            return result
        except RuntimeError as error:
            if not is_capacity_rejection(error):
                raise
        budget_deadline = time.monotonic() + float(os.getenv(
            'KVCACHED_NATIVE_ELASTIC_WAIT_S', '10'))
        while time.monotonic() < budget_deadline:
            time.sleep(0.05)
            try:
                result = self.native_arena.transition(required)
                maybe_pub = getattr(self, '_maybe_publish_gate_shm', None)
                if maybe_pub is not None:
                    maybe_pub()
                return result
            except RuntimeError as error:
                if not is_capacity_rejection(error):
                    raise
        raise RuntimeError('elastic residency waited for the shared KV budget')

    def _budget_pressure(self):
        """Whether the shared ledger is tight enough to justify a fence.

        The base protocol reclaimed unowned pages on every execution step.
        That keeps a peer engine growable but fences the device each step, so
        only pay it once the mapped budget is close to exhausted.
        """
        try:
            threshold = float(os.getenv(
                'KVCACHED_NATIVE_EXEC_RECLAIM_UTILIZATION', '0.85'))
            state = self.native_arena.operations.physical_budget_state()
            budget = int(state.get('budget_bytes', 0) or 0)
            charged = int(state.get('charged_bytes', 0) or 0)
        except Exception:
            return True
        if budget <= 0:
            return True
        return charged >= budget * threshold

    def kv_connector_drain(self, timeout_s=10.0):
        """Wait out in-flight copies without touching the connector queues.

        ``get_finished`` belongs to the engine step and consumes completion
        events; calling it from a control RPC corrupts the executor protocol.
        Poll the backend's recorded events instead, then release our pins.
        The scheduler-side block references still need one keepalive engine
        step before a prefix-cache reset.
        """
        result = {'drained': False, 'pending_events': None,
                  'executions': None}
        try:
            from vllm.distributed.kv_transfer import get_kv_transfer_group
            conn = get_kv_transfer_group()
        except Exception as error:  # noqa: BLE001
            result['skipped'] = repr(error)[:120]
            return result
        events = []
        for name in ('_load_events', '_store_events'):
            try:
                events.extend(list(getattr(conn, name, ()) or ()))
            except Exception:  # noqa: BLE001
                pass
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        while True:
            pending = 0
            for _idx, event in events:
                try:
                    if not event.query():
                        pending += 1
                except Exception:  # noqa: BLE001
                    # An unqueryable event is conservatively pending.
                    pending += 1
            owners, _layout = _connector_layout(self)
            if owners is not None:
                owners.collect_completed()
            executions = len(getattr(owners, '_executions', {})) \
                if owners is not None else 0
            result.update(pending_events=pending, executions=executions)
            if pending == 0 or time.monotonic() >= deadline:
                result['drained'] = pending == 0
                break
            time.sleep(0.05)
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
        role = os.getenv('KVCACHED_NATIVE_ROLE', '') or native_gate.role() or 'default'
        device_key = os.getenv('KVCACHED_NATIVE_DEVICE_KEY', '').strip()
        path = os.getenv('KVCACHED_NATIVE_SHM_PATH') or default_shm_path(
            role, world, device_key)
        try:
            shm = GateTelemetryShm(path, world)
        except Exception:  # noqa: BLE001
            return None
        self._gate_shm = shm
        return shm

    def _publish_gate_shm(self, row=None):
        shm = self._ensure_gate_shm()
        if shm is None or not native_gate.installed():
            return False
        if row is None:
            budget = native_gate.budget_state() or {}
            free_bytes, total_bytes = native_gate.device_mem_info()
            if free_bytes is not None:
                import time as _time
                self._cached_free_bytes = int(free_bytes)
                self._cached_free_ts = _time.monotonic()
            if total_bytes is not None:
                self._cached_total_bytes = total_bytes
            else:
                total_bytes = getattr(self, '_cached_total_bytes', None)
            row = dict(
                ok=True,
                pressure=bool(native_gate.pressure()),
                peer_release_pending=bool(native_gate.peer_release_pending()),
                non_kv_bytes=int(native_gate.non_kv_bytes() or 0),
                mapped_bytes=int(native_gate.mapped_bytes() or 0),
                budget_bytes=int(budget.get('budget_bytes') or 0),
                charged_bytes=budget.get('charged_bytes'),
                active_physical_bytes=native_gate.active_physical_bytes(),
                total_bytes=total_bytes,
                free_bytes=free_bytes,
            )
        shm.write_rank(self.rank, row)
        self._gate_shm_last_publish_ts = time.monotonic()
        return True

    def _maybe_publish_gate_shm(self):
        if os.getenv('KVCACHED_NATIVE_SHM_TELEMETRY') != '1':
            return False
        try:
            interval = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_SHM_PUBLISH_INTERVAL_S', '0.25')))
        except ValueError:
            interval = 0.25
        now = time.monotonic()
        if now - getattr(self, '_gate_shm_last_publish_ts', 0.0) < interval:
            return False
        return self._publish_gate_shm()

    def _make_host_copy_kwargs(self):
        """Build NPU-thread-safe D2H/H2D copy callbacks using tensor.copy_().

        The Host L2 bulk store lives in pageable memory; only a small pinned
        staging buffer touches the NPU. Large capacities therefore never fill
        CANN's pinned-memory address tables (the 48 GiB GetLocationType case).
        """
        device = getattr(self, 'device', None)
        npu_mod = getattr(torch, 'npu', None)
        try:
            staging_bytes = max(1 << 20, int(os.getenv(
                'KVCACHED_NATIVE_HOST_L2_STAGING_BYTES', str(512 << 20))))
        except ValueError:
            staging_bytes = 512 << 20
        d2h_staging = {'buf': None}
        h2d_staging = {'buf': None}

        def _scratch(holder, length):
            buf = holder['buf']
            if buf is None or buf.numel() < length:
                cap = max(int(length), staging_bytes)
                try:
                    buf = torch.empty(cap, dtype=torch.uint8,
                                      pin_memory=True)
                except Exception:  # noqa: BLE001
                    buf = torch.empty(cap, dtype=torch.uint8)
                holder['buf'] = buf
            return buf[:length]
        d2h_stream = [None]
        h2d_stream = None
        if npu_mod is not None and hasattr(npu_mod, 'Stream'):
            try:
                h2d_stream = npu_mod.Stream()
            except Exception:  # noqa: BLE001
                h2d_stream = None

        def thread_init():
            if npu_mod is None:
                return
            if device is not None and hasattr(npu_mod, 'set_device'):
                npu_mod.set_device(device)
            if hasattr(npu_mod, 'Stream'):
                d2h_stream[0] = npu_mod.Stream()

        def copy_d2h(src_buf, length):
            length = int(length)
            stream = d2h_stream[0]
            scratch = _scratch(d2h_staging, length)
            ctx = (npu_mod.stream(stream)
                   if (npu_mod is not None and stream is not None)
                   else nullcontext())
            with ctx:
                scratch.copy_(src_buf, non_blocking=(stream is not None))
            if stream is not None:
                stream.synchronize()
            # Bulk storage is pageable: the pinned scratch only stages the
            # device transfer and is reused for every block.
            host = torch.empty(length, dtype=torch.uint8)
            host.copy_(scratch)
            return host

        def sync_d2h():
            stream = d2h_stream[0]
            if stream is not None:
                stream.synchronize()

        def copy_h2d(dst_storage, offset, host_buf, length):
            length = int(length)
            scratch = _scratch(h2d_staging, length)
            scratch.copy_(host_buf[:length])
            ctx = (npu_mod.stream(h2d_stream)
                   if (npu_mod is not None and h2d_stream is not None)
                   else nullcontext())
            with ctx:
                dst_storage[offset:offset + length].copy_(
                    scratch, non_blocking=(h2d_stream is not None))

        def sync_h2d():
            if h2d_stream is not None:
                h2d_stream.synchronize()

        return dict(
            copy_d2h=copy_d2h,
            copy_h2d=copy_h2d,
            sync_d2h=sync_d2h,
            sync_h2d=sync_h2d,
            thread_init=thread_init,
        )

    def _ensure_host_offload(self):
        if os.getenv('KVCACHED_NATIVE_ASYNC_HOST_OFFLOAD') != '1':
            return None
        mgr = getattr(self, '_host_offload', None)
        if mgr is not None:
            return mgr
        from kvcached.integration.vllm.native_host_offload import (
            AsyncHostOffloadManager)
        try:
            budget = max(0, int(os.getenv(
                'KVCACHED_NATIVE_OFFLOAD_HOST_BUDGET_BYTES', str(32 << 30))))
        except ValueError:
            budget = 32 << 30
        mgr = AsyncHostOffloadManager(budget, **self._make_host_copy_kwargs())
        self._host_offload = mgr
        return mgr

    def _ensure_host_l2(self):
        if os.getenv('KVCACHED_NATIVE_HOST_L2') != '1':
            return None
        mgr = getattr(self, '_host_l2', None)
        if mgr is not None:
            return mgr
        from kvcached.integration.vllm.native_host_offload import (
            HashHostOffloadManager)
        try:
            budget = max(0, int(os.getenv(
                'KVCACHED_NATIVE_HOST_L2_BUDGET_BYTES', str(16 << 30))))
        except ValueError:
            budget = 16 << 30
        mgr = HashHostOffloadManager(budget, **self._make_host_copy_kwargs())
        self._host_l2 = mgr
        return mgr

    def _flush_host_l2(self):
        """Drain in-flight D2H reads before any page can be unmapped.

        The background DMA reads live VMM pages. Retiring or overwriting one of
        those pages while the copy is in flight corrupts the device task queue
        (GroupedMatmul/HCCL failures), so every unmap path waits here first.
        """
        mgr = getattr(self, '_host_l2', None)
        if mgr is None:
            return
        try:
            if int(mgr.status().get('pending', 0)) > 0:
                mgr.flush()
        except Exception:  # noqa: BLE001
            pass

    def _host_l2_gate_action(self, action, block_ids, block_items, targets):
        mgr = self._ensure_host_l2()
        if mgr is None:
            return dict(skipped='host-l2-off')
        arena = self.native_arena
        if action == 'l2_cancel_inflight':
            cancelled = mgr.cancel_inflight(block_ids or ())
            if cancelled:
                # Cancelling only bumps generations; the DMA already reading a
                # page must finish before that page is reused.
                try:
                    mgr.flush()
                except Exception:  # noqa: BLE001
                    pass
            return dict(cancelled=cancelled, host_bytes=mgr.status()['bytes'])
        owners = getattr(self, 'native_owners', None)
        layout = getattr(owners, 'layout', None) if owners is not None else None
        if layout is None:
            return dict(skipped='no-layout')
        if action == 'l2_restore':
            res = mgr.restore_to_blocks(
                targets or (), layout,
                ensure_fn=arena.ensure, raw_storages=arena.raw)
            return dict(res, host_bytes=mgr.status()['bytes'], l2_status=mgr.status())
        if action == 'l2_mirror':
            from kvcached.integration.vllm.native_host_offload import (
                ordered_group_spans)
            specs = []
            mapped = arena.residency.mapped
            for src_bid, group_id, bhash in (block_items or ()):
                src_bid = int(src_bid)
                group_id = int(group_id)
                req_pages = layout.pages_for(((group_id, src_bid),))
                if not req_pages or any(
                        offsets - mapped.get(k, set())
                        for k, offsets in req_pages.items()):
                    continue
                intervals = ordered_group_spans(layout, group_id, src_bid)
                if not intervals:
                    continue
                segments = [
                    (end - start, arena.raw[key][start:end])
                    for key, start, end in intervals
                ]
                specs.append((src_bid, group_id, bhash, segments))
            queued = mgr.enqueue_mirror(specs)
            l2_st = mgr.status()
            return dict(
                queued=queued,
                ready_hashes=mgr.ready_hashes(),
                host_bytes=l2_st['bytes'],
                l2_status=l2_st,
            )
        return dict(skipped='unknown-action')

    def _offload_gate_action(self, action, block_ids, block_hashes):
        mgr = self._ensure_host_offload()
        if mgr is None:
            return dict(skipped='offload-off')
        arena = self.native_arena
        if action == 'offload_drop':
            dropped = mgr.invalidate(block_ids or ())
            return dict(dropped=dropped, host_bytes=mgr.status()['bytes'])
        if action == 'offload_restore':
            res = mgr.restore_batch(
                block_hashes or {}, ensure_fn=arena.ensure, raw_storages=arena.raw)
            return dict(res, host_bytes=mgr.status()['bytes'])
        if action == 'offload_mirror':
            owners = getattr(self, 'native_owners', None)
            layout = getattr(owners, 'layout', None) if owners is not None else None
            if layout is None:
                return dict(skipped='no-layout')
            specs = {}
            mapped = arena.residency.mapped
            for bid, bhash in (block_hashes or {}).items():
                pairs = [(group, bid) for group in layout.groups]
                req_pages = layout.pages_for(pairs)
                if not req_pages or any(
                        offsets - mapped.get(k, set())
                        for k, offsets in req_pages.items()):
                    continue
                seen = set()
                segments = []
                for span in layout.spans:
                    if bid >= span.num_blocks:
                        continue
                    start, end = span.interval(bid)
                    seg_key = (span.storage, start, end - start)
                    if seg_key in seen:
                        continue
                    seen.add(seg_key)
                    segments.append((span.storage, start, end - start,
                                     arena.raw[span.storage][start:end]))
                if segments:
                    specs[bid] = (bhash, req_pages, segments)
            queued = mgr.enqueue_mirror(specs)
            return dict(
                queued=queued,
                mirrored_blocks=list(mgr.mirrored_blocks().items()),
                host_bytes=mgr.status()['bytes'],
            )
        return dict(skipped='unknown-action')

    def kvcached_native_gate(self, action='idle', block_ids=None,
                             limit_bytes=None, block_hashes=None,
                             block_items=None, targets=None):
        """Rank-local gate hook for a multi-process scheduler.

        The scheduler cannot see this process's arena, so it asks each rank to
        retire its own unowned pages at an idle or pressure point. Returns the
        local ledger state and the bytes retired here.
        """
        response = dict(rank=self.rank, action=action, ok=False,
                        pressure=False, peer_release_pending=False, reclaimed=0,
                        mapped_bytes=0, free_bytes=None,
                        total_bytes=None, non_kv_bytes=0)
        arena = self.native_arena
        if arena is None:
            response['skipped'] = 'no-arena'
            return response
        if not native_gate.installed():
            response['skipped'] = 'gate-off'
            return response
        try:
            if action in ('idle', 'maintenance', 'reclaim_excluding'):
                self._flush_host_l2()
            response['pressure'] = bool(native_gate.pressure())
            response['peer_release_pending'] = bool(
                native_gate.peer_release_pending())
            response['non_kv_bytes'] = int(native_gate.non_kv_bytes())
            if action == 'idle':
                if response['pressure'] or response['peer_release_pending']:
                    response['reclaimed'] = int(native_gate.reclaim_idle())
            elif action == 'maintenance':
                response['reclaimed'] = native_gate.reclaim_unowned(
                    limit_bytes, block_ids or ())
            elif action == 'reclaim_excluding':
                if block_ids:
                    response['reclaimed'] = int(
                        native_gate.reclaim_excluding(list(block_ids)))
                else:
                    response['reclaimed'] = int(native_gate.reclaim_idle())
            elif action in ('offload_mirror', 'offload_drop', 'offload_restore'):
                response.update(self._offload_gate_action(
                    action, block_ids, block_hashes))
            elif action in ('l2_mirror', 'l2_cancel_inflight', 'l2_restore'):
                response.update(self._host_l2_gate_action(
                    action, block_ids, block_items, targets))
            elif action != 'status':
                response['skipped'] = 'unknown-action'
                return response
            response['mapped_bytes'] = int(native_gate.mapped_bytes())
            response['pressure'] = bool(native_gate.pressure())
            budget = native_gate.budget_state() or {}
            response['budget_bytes'] = int(budget.get('budget_bytes') or 0)
            response['charged_bytes'] = int(budget.get('charged_bytes') or 0)
            response['active_physical_bytes'] = native_gate.active_physical_bytes()
            free_bytes, total_bytes = native_gate.device_mem_info()
            if free_bytes is not None:
                import time as _time
                self._cached_free_bytes = int(free_bytes)
                self._cached_free_ts = _time.monotonic()
            if total_bytes is not None:
                self._cached_total_bytes = total_bytes
            else:
                total_bytes = getattr(self, '_cached_total_bytes', None)
            response['total_bytes'] = total_bytes
            response['free_bytes'] = free_bytes
            response['ok'] = True
            publish = getattr(self, '_publish_gate_shm', None)
            if publish is not None:
                publish(response)
        except Exception as error:
            response['error'] = repr(error)[:160]
        return response

    def _native_status(self):
        arena = self.native_arena
        layout = self.native_owners.layout
        return dict(arena.residency.status(), elastic=self.native_elastic,
                    instance_name=arena.instance_name,
                    epoch=self.native_epoch, steps=self.native_steps,
                    rank=self.rank, dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
                    pid=os.getpid(), device=str(self.device), groups=len(layout.groups),
                    graph_replays=self.native_graph_replays, graph_captures=self.native_graph_captures,
                    physical_device=arena.operations.current_device_pci_bus_id(),
                    physical_budget=dict(arena.operations.physical_budget_state()),
                    group_blocks=layout.block_counts, spans=len(layout.spans),
                    layout_page_cache=layout.cache_status(),
                    base_addresses={key: raw.data_ptr() for key, raw in arena.raw.items()},
                    capacity_mode=self.native_capacity_enabled,
                    spare_bytes_limit=self.native_spare_bytes,
                    spare_capacity_retries=arena.spare_retries,
                    memory_profile=arena.profile,
                    budget=self.native_budget.status(arena.residency.storages,
                        arena.residency.mapped, self.native_owners.required_pages()),
                    owners=self.native_owners.snapshot(),
                    ownership_incremental=dict(
                        updates=self.native_owners.incremental_updates,
                        rebuilds=self.native_owners.incremental_rebuilds))

    def kvcached_native_prepare(self, snapshot, candidate_ids, budget, ticket, *, release_spares=False):
        """Return every TP response before the scheduler makes an admission.

        No inference is launched here. Local pages may be released before a
        clean growth miss; only unowned contents are discarded. Failed TP
        grants are reconciled by the scheduler before allocation can proceed.
        """
        if not self.native_capacity_enabled or self.native_arena is None:
            raise RuntimeError('Native capacity mode is not initialized')
        fatal = None
        rejection = None
        try:
            if type(ticket) is not int or ticket <= self.native_capacity_ticket:
                raise ValueError('Stale native capacity ticket')
            self.native_capacity_ticket = ticket
            layout = self.native_owners.layout
            if (snapshot.version != 1 or snapshot.num_groups != len(layout.groups)
                    or set(layout.block_counts.values()) != {snapshot.num_blocks}):
                raise ValueError('Native admission layout mismatch')
            if type(release_spares) is not bool:
                raise ValueError('release_spares must be boolean')
            changed = budget['revision'] != self.native_budget.budget.revision
            self.native_budget.apply(NativeBudget(**budget))
            self.native_owners.replace({**snapshot.owners, 'admission': [
                (group, block) for group in layout.groups for block in candidate_ids]})
            arena = self.native_arena
            required = self.native_owners.required_pages()
            if not self.native_budget.permits(arena.residency.storages,
                                              arena.residency.mapped, required):
                rejection = 'instance_limit'
            else:
                self._transition_native(required, snapshot,
                    release_spares=release_spares or changed)
        except Exception as error:
            if (not self.native_arena.residency.poisoned
                    and is_capacity_rejection(error)):
                rejection = str(error)
            else:
                fatal = repr(error)
        return dict(rank=self.rank, ticket=ticket, ok=fatal is None and rejection is None,
                    fatal=fatal, rejection=rejection,
                    budget=self.native_budget.status(self.native_arena.residency.storages,
                        self.native_arena.residency.mapped, self.native_owners.required_pages()))

    def kvcached_native_control(self, action='status'):
        if self.native_arena is None:
            raise RuntimeError("Native residency is not initialized")
        started = time.monotonic()
        before, total = torch.npu.mem_get_info()
        reclaimed = 0
        rejection = None
        if action == 'elastic':
            reclaimed = self.native_arena.residency.reclaim(self.native_owners.required_pages())
            self.native_elastic = True
        elif action == 'held':
            if self.native_capacity_enabled:
                rejection = 'held_disabled_in_capacity_mode: use kvcached_native_budget'
            else:
                try:
                    self.native_arena.ensure(self.native_arena.residency.full())
                except RuntimeError as error:
                    if self.native_arena.residency.poisoned or not is_capacity_rejection(error):
                        raise
                    # Return a normal RPC result on every TP worker.
                    rejection = str(error)
            if rejection is None:
                torch.npu.synchronize()
                self.native_elastic = False
        elif action == 'trim_allocator':
            torch.npu.synchronize()
            torch.npu.empty_cache()
        elif action != 'status':
            raise ValueError(f"Unknown residency action {action!r}")
        after, _ = torch.npu.mem_get_info()
        result = dict(self._native_status(), action=action, ok=rejection is None,
                      rejection=rejection, reclaimed_bytes=reclaimed,
                      capacity_relief_attempts=self.native_arena.capacity_relief_attempts,
                      last_capacity_relief=self.native_arena.last_capacity_relief,
                      driver_free_before=before, driver_free_after=after, driver_total=total,
                      elapsed_ms=(time.monotonic() - started) * 1000)
        print('KVCACHED_GENERIC_CONTROL ' + json.dumps(result), flush=True)
        return result


def _install_sleep_prefix_patch() -> None:
    """Keep the prefix cache across sleep when the arena retains the KV pages.

    The native adapter runs with the legacy autopatcher disabled, so the hook
    is installed here, in the process that serves the sleep utility call.
    Only opt-in deployments with KVCACHED_NATIVE_KEEP_PREFIX_ON_SLEEP=1 lose
    vLLM's default clear-cache behaviour; the KV pages themselves are owned by
    the arena and survive the weight offload either way.
    """
    try:
        from vllm.v1.engine.core import EngineCore
    except Exception as error:  # noqa: BLE001
        print('KVCACHED_SLEEP_PATCH_SKIP ' + repr(error)[:120], flush=True)
        return
    original = getattr(EngineCore, 'sleep', None)
    if original is None or getattr(original, '_kvcached_keep_prefix', False):
        return

    def sleep(engine, level=1, mode='abort'):
        keep = os.getenv('KVCACHED_NATIVE_KEEP_PREFIX_ON_SLEEP') == '1'
        print('KVCACHED_SLEEP_KEEP level=%s keep=%s' % (level, keep), flush=True)
        if level < 1 or not keep:
            return original(engine, level, mode)
        original_pause = engine.pause_scheduler

        def pause(mode='abort', clear_cache=True):
            return original_pause(mode=mode, clear_cache=False)

        engine.pause_scheduler = pause
        try:
            return original(engine, level, mode)
        finally:
            engine.pause_scheduler = original_pause

    sleep._kvcached_keep_prefix = True
    EngineCore.sleep = sleep


_install_sleep_prefix_patch()
