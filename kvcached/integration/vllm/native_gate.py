# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""In-process residency gate for elastic (non-capacity) serving.

Elastic mode must never fence the engine between decode steps: growth maps the
missing pages and retirement waits for an idle scheduling point. The gate is a
process-wide handle because a tensor-parallel-1 engine runs the scheduler and
the worker in one process, and the scheduler is the only place that can evict
the prefix blocks whose pages retirement is allowed to release.
"""

import hashlib
import json
import os
import time

_arena = None
_owners = None
_active_phys_cache = None


def install(arena, owners):
    global _arena, _owners, _active_phys_cache
    if owners is None:
        # A worker registers before reshape publishes the owner table would
        # keep a permanent None here, and every idle reclaim would return 0
        # while the RPC still reported success. Fail loudly instead.
        raise ValueError('Native gate requires a validated owner table')
    _arena = arena
    _owners = owners
    _active_phys_cache = None
    return _arena


def clear():
    global _arena, _owners, _active_phys_cache
    _arena = None
    _owners = None
    _active_phys_cache = None
    _restore_stats.update(attempted=0, succeeded=0, failed=0, failed_bytes=0)


def layout_description():
    if not installed():
        raise ValueError('Native layout is not installed')
    return dict(version=1, rank=0, **_owners.layout.describe())


def installed():
    return _arena is not None and _owners is not None


def active_physical_bytes():
    """Physical pages that cannot be released by evicting every cold prefix.

    Shared pages count once and remain charged when any request, native pin,
    or non-transient execution still owns a block on them. Transient
    ``async-drop-*`` fences only protect dropped pages from premature unmap
    until the in-flight batch finishes and must not inflate admission/pressure
    watermarks or trigger premature REUSE_MAPPED prefix overwrites.
    """
    global _active_phys_cache
    if not installed():
        return None
    try:
        rev = getattr(_owners, 'revision', None)
        cache_key = (id(_owners), rev) if rev is not None else None
        if (cache_key is not None and _active_phys_cache is not None
                and _active_phys_cache[0] == cache_key):
            return _active_phys_cache[1]
        blocks = set()
        for owner, pairs in _owners._owners.items():
            if owner != 'prefix':
                blocks.update(pairs)
        for identity, (execution, _) in _owners._executions.items():
            if not str(identity).startswith('async-drop-'):
                blocks.update(execution)
        layout = _owners.layout
        block_pages = getattr(layout, '_pages_for_block', None)
        if block_pages is not None:
            pages = {key: set() for key in layout.storages}
            for group, block in blocks:
                for key, offsets in block_pages(group, block):
                    pages[key].update(offsets)
        else:
            pages = layout.pages_for(blocks)
        total = sum(len(offsets) * _arena.residency.storages[key].page_bytes
                    for key, offsets in pages.items())
        if cache_key is not None:
            _active_phys_cache = (cache_key, total)
        return total
    except Exception:
        return None


def pressure(threshold=None):
    """Whether the shared ledger is mapped close to its sampled budget."""
    if _arena is None:
        return False
    if threshold is None:
        try:
            threshold = float(os.getenv(
                'KVCACHED_NATIVE_IDLE_RECLAIM_UTILIZATION', '0.8'))
        except ValueError:
            threshold = 0.8
    if threshold <= 0:
        return True
    try:
        state = _arena.operations.physical_budget_state()
        budget = int(state.get('budget_bytes', 0) or 0)
        charged = int(state.get('charged_bytes', 0) or 0)
    except Exception:
        return True
    return budget <= 0 or charged >= budget * threshold


def budget_state():
    """Sampled physical budget for the shared ledger, or an empty dict."""
    if _arena is None:
        return {}
    try:
        return dict(_arena.operations.physical_budget_state())
    except Exception:  # noqa: BLE001
        return {}


def _instance_name():
    try:
        return str(_arena.instance_name)
    except Exception:
        return 'unknown'


def _device_key():
    explicit = os.getenv('KVCACHED_NATIVE_DEVICE_KEY', '').strip()
    if explicit:
        return explicit
    try:
        return str(_arena.operations.current_device_pci_bus_id())
    except Exception:
        try:
            return str(_arena.device)
        except Exception:
            return 'default'


def handoff_path():
    digest = hashlib.sha1(_device_key().encode()).hexdigest()[:12]
    directory = os.getenv('KVCACHED_NATIVE_HANDOFF_DIR', '/dev/shm')
    return os.path.join(directory, 'kvcached-native-handoff-%s.json' % digest)


def request_peer_release(bytes_=0, reason=''):
    """Ask the other engine on this device to retire unowned pages now."""
    if _arena is None:
        return False
    payload = dict(ts=time.time(), source=_instance_name(),
                   source_role=os.getenv('KVCACHED_NATIVE_ROLE', '').strip(),
                   bytes=int(bytes_), reason=str(reason)[:80])
    path = handoff_path()
    try:
        temporary = path + '.tmp'
        with open(temporary, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle)
        os.replace(temporary, path)
        return True
    except Exception:
        return False


def peer_release_pending(ttl_s=None):
    """Whether a fresh release request from another engine is outstanding."""
    if _arena is None:
        return False
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_HANDOFF_TTL_S', '30'))
        with open(handoff_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        source_role = payload.get('source_role')
        if (source_role
                and source_role == os.getenv('KVCACHED_NATIVE_ROLE', '').strip()):
            return False
        if payload.get('source') == _instance_name():
            return False
        return (time.time() - float(payload.get('ts', 0))) <= ttl_s
    except Exception:
        return False


def clear_peer_release():
    """Drop our own request once the page that needed it fit."""
    try:
        path = handoff_path()
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('source') == _instance_name():
            os.unlink(path)
    except Exception:
        pass


def role():
    return os.getenv('KVCACHED_NATIVE_ROLE', '')


def _shrink_path():
    digest = hashlib.sha1(_device_key().encode()).hexdigest()[:12]
    directory = os.getenv('KVCACHED_NATIVE_HANDOFF_DIR', '/dev/shm')
    return os.path.join(directory, 'kvcached-native-shrink-%s.json' % digest)


def shrink_path():
    return _shrink_path()


def _write_json(path, payload):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle)
    os.replace(temporary, path)


def request_shrink(target_role, target_bytes, generation):
    """Ask the engine with ``target_role`` to release down to a byte target."""
    try:
        _write_json(_shrink_path(), dict(
            ts=time.time(), target=str(target_role), bytes=int(target_bytes),
            generation=int(generation)))
        return True
    except Exception:
        return False


def shrink_request(ttl_s=None):
    """The outstanding shrink request addressed to this engine, if fresh."""
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_HANDOFF_TTL_S', '30'))
        with open(_shrink_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('target') != role():
            return None
        if (time.time() - float(payload.get('ts', 0))) > ttl_s:
            return None
        # The controller clears the request after the wake; until then an
        # answered generation must not be re-applied on every later step.
        try:
            with open(_shrink_path() + '.ack', encoding='utf-8') as handle:
                ack = json.load(handle)
            if int(ack.get('generation', -1)) == int(payload.get('generation')):
                return None
        except Exception:
            pass
        return payload
    except Exception:
        return None


def device_mem_info():
    """Return (free_bytes, total_bytes) in one runtime query, or (None, None)."""
    try:
        import torch
        free, total = torch.npu.mem_get_info()
        return int(free), int(total)
    except Exception:
        return None, None


def device_free_bytes():
    """Device free memory at this instant, if the runtime can report it."""
    return device_mem_info()[0]


def device_total_bytes():
    """Device total memory at this instant, if the runtime can report it."""
    return device_mem_info()[1]


def shrink_hold(ttl_s=None):
    """True between our shrink ACK and the controller clearing the request.

    The ACK promises the peer room for its restore; the controller only opens
    the wake window after it reads the ACK, so without this hold the pressure
    engine resumes growing in between and takes the room back. The controller
    deletes the request file once /wake_up returns, so the honest hold is
    short; the TTL only bounds a crashed controller.
    """
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_SHRINK_HOLD_TTL_S', '30'))
        with open(_shrink_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('target') != role():
            return False
        if time.time() - float(payload.get('ts', 0)) > ttl_s:
            return False
        with open(_shrink_path() + '.ack', encoding='utf-8') as handle:
            ack = json.load(handle)
        return int(ack.get('generation', -1)) == int(payload.get('generation'))
    except Exception:
        return False


def ack_shrink(generation, mapped_bytes, free_bytes=None):
    """Answer a shrink request with the mapped bytes and the device free bytes.

    The mapped figure is the shrink channel's old contract. The free figure is
    what lets the controller decide whether the peer's restore actually fits:
    a third tenant on a shared card moves device free without changing our
    ledger.
    """
    try:
        payload = dict(ts=time.time(), role=role(), generation=int(generation),
                       mapped_bytes=int(mapped_bytes))
        if free_bytes is None:
            free_bytes = device_free_bytes()
        if free_bytes is not None:
            payload['free_bytes'] = int(free_bytes)
        _write_json(_shrink_path() + '.ack', payload)
        return True
    except Exception:
        return False


def shrink_ack(generation, ttl_s=None):
    """Mapped bytes reported by the shrinking engine for this generation."""
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_HANDOFF_TTL_S', '30'))
        with open(_shrink_path() + '.ack', encoding='utf-8') as handle:
            payload = json.load(handle)
        if int(payload.get('generation', -1)) != int(generation):
            return None
        if (time.time() - float(payload.get('ts', 0))) > ttl_s:
            return None
        return int(payload.get('mapped_bytes', 0))
    except Exception:
        return None


def wake_path():
    digest = hashlib.sha1(_device_key().encode()).hexdigest()[:12]
    directory = os.getenv('KVCACHED_NATIVE_HANDOFF_DIR', '/dev/shm')
    return os.path.join(directory, 'kvcached-native-wake-%s.json' % digest)


def begin_wake_window(ttl_s=None):
    """Mark that the sleeping peer is being woken on this device.

    The shrinking engine committed its mapped bytes in the ACK; any growth
    between that answer and the end of the wake eats the room the peer's
    restore needs, so growth waits the window out.
    """
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_WAKE_WINDOW_S', '60'))
        _write_json(wake_path(), dict(ts=time.time(), ttl_s=float(ttl_s)))
        return True
    except Exception:
        return False


def end_wake_window():
    try:
        os.unlink(wake_path())
        return True
    except Exception:
        return False


def wake_in_progress():
    """Whether a peer wake window is open and has not expired."""
    try:
        with open(wake_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        ttl = float(payload.get('ttl_s') or os.getenv(
            'KVCACHED_NATIVE_WAKE_WINDOW_S', '60'))
        return (time.time() - float(payload.get('ts', 0))) <= ttl
    except Exception:
        return False


def mapped_bytes():
    try:
        return int(_arena.residency.status()['mapped_bytes'])
    except Exception:
        return 0


def reclaim_excluding(block_ids):
    """Retire pages of the given blocks now, at an empty scheduling point.

    The scheduler evicted the blocks; their pages are still owners until the
    next snapshot, so exclude them explicitly and run one transition. The
    exclusion happens on logical owners, never on physical pages: a page that
    a live block shares with an evicted one must stay mapped.
    """
    if _arena is None or _owners is None or not block_ids:
        return 0
    try:
        collect = getattr(_owners, 'collect_completed', None)
        if callable(collect):
            collect()
        layout = _owners.layout
        pairs = [(group, block) for group in layout.groups for block in block_ids]
        required = _owners.required_pages_excluding(pairs)
        return int(_arena.transition(required)['reclaimed_bytes'])
    except Exception as error:
        print('KVCACHED_NATIVE_SHRINK_FAILED ' + repr(error)[:160], flush=True)
        return 0


def reclaim_unowned(limit_bytes, block_ids=()):
    """Bounded, fenced retirement; exclusions are logical owners, not pages."""
    if _arena is None or _owners is None:
        raise RuntimeError('Native owner table is unavailable')
    collect = getattr(_owners, 'collect_completed', None)
    if callable(collect):
        collect()
    if block_ids:
        pairs = [(group, block) for group in _owners.layout.groups
                 for block in block_ids]
        required = _owners.required_pages_excluding(pairs)
    else:
        required = _owners.required_pages()
    return int(_arena.reclaim_unowned(required, limit_bytes))


def reclaim_idle():
    """Fence and retire unowned pages at an idle scheduling point.

    Only the scheduler's empty step may call this: the physical transition
    waits for in-flight work, which is free when nothing was scheduled.
    """
    if _arena is None or _owners is None:
        return 0
    try:
        collect = getattr(_owners, 'collect_completed', None)
        if callable(collect):
            collect()
        reclaimed = int(
            _arena.transition(_owners.required_pages())['reclaimed_bytes'])
    except Exception as error:
        print('KVCACHED_NATIVE_IDLE_RECLAIM_FAILED ' + repr(error)[:200],
              flush=True)
        return 0
    if reclaimed:
        # Without this line a dead retirement path is indistinguishable from a
        # ledger that simply had nothing to retire.
        print('KVCACHED_NATIVE_GATE_RECLAIM ' + json.dumps(
            dict(reclaimed=reclaimed)), flush=True)
    return reclaimed


# --- Host-backed prefix cache -------------------------------------------
# Cold prefix pages can move to host while their blocks stay registered in
# vLLM's prefix cache. A later hit restores the bytes before the step runs; a
# block that is evicted or reused drops its copy, so a stale page can never be
# written into a block that now holds a different prefix.
_non_kv_bytes = None


def set_non_kv_bytes(value):
    """Device bytes the pressure engine uses outside its KV arena."""
    global _non_kv_bytes
    try:
        _non_kv_bytes = int(value)
    except (TypeError, ValueError):
        _non_kv_bytes = None


def non_kv_bytes():
    return _non_kv_bytes


# (storage key, page offset) -> (packed host buffer, host offset, length)
# Buffers are packed by actual chunk length: the last page of an allocation
# may be shorter than the page granularity.
_offload_pages = {}
_offload_blocks = {}   # block id -> {"hash": block hash, "pages": [(key, offset), ...]}
_offload_bytes = 0
_restore_failures = {}  # block id -> consecutive ensure() failures
_restore_stats = {"attempted": 0, "succeeded": 0, "failed": 0, "failed_bytes": 0}


def restore_stats():
    """Counters for host-backed prefix restore attempts and rejections."""
    return dict(_restore_stats)


def available_budget_bytes():
    """Remaining VMM physical budget in bytes, or None if no cap is configured."""
    state = budget_state()
    if not state:
        return None
    try:
        budget = int(state.get('budget_bytes', 0) or 0)
        charged = int(state.get('charged_bytes', 0) or 0)
    except (TypeError, ValueError):
        return None
    if budget <= 0:
        return None
    return max(0, budget - charged)


def offloaded_block_ids():
    return tuple(_offload_blocks)


def offloaded_bytes(block_id):
    """Device bytes a host-backed block needs before it can be read again."""
    entry = _offload_blocks.get(block_id)
    if entry is None:
        return 0
    return sum(_offload_pages[pair][2] for pair in entry['pages']
               if pair in _offload_pages)


def offload_status():
    return {"blocks": len(_offload_blocks), "pages": len(_offload_pages),
            "bytes": _offload_bytes}


def _offload_budget():
    try:
        return int(os.getenv('KVCACHED_NATIVE_OFFLOAD_HOST_BUDGET_BYTES',
                             str(16 << 30)))
    except ValueError:
        return 16 << 30


def _block_pages(block_ids):
    layout = _owners.layout
    pages = {}
    for block_id in block_ids:
        pairs = [(group, block_id) for group in layout.groups]
        for key, offsets in layout.pages_for(pairs).items():
            pages.setdefault(key, set()).update(offsets)
    return pages


def block_bytes(block_id):
    """Device page bytes touched by ``block_id`` across registered storages."""
    if _arena is None or _owners is None:
        return 0
    try:
        storages = _arena.residency.storages
        pages = _block_pages([block_id])
        return sum(len(offsets) * int(storages[key].page_bytes)
                   for key, offsets in pages.items() if key in storages)
    except Exception:  # noqa: BLE001
        return 0


def unmapped_bytes_for_blocks(block_ids):
    """Bytes of unmapped pages currently backing ``block_ids``."""
    if _arena is None or _owners is None or not block_ids:
        return 0
    try:
        storages = _arena.residency.storages
        mapped = _arena.residency.mapped
        pages = _block_pages(block_ids)
        total = 0
        for key, offsets in pages.items():
            storage = storages.get(key)
            if storage is None:
                continue
            missing = set(offsets) - set(mapped.get(key, ()))
            total += len(missing) * int(storage.page_bytes)
        return total
    except Exception:  # noqa: BLE001
        return 0


def ensure_blocks(block_ids):
    """Ensure physical backing for ``block_ids``; returns False on failure."""
    if _arena is None or _owners is None or not block_ids:
        return True
    try:
        wanted = {key: set() for key in _arena.residency.storages}
        for key, offsets in _block_pages(block_ids).items():
            if key in wanted:
                wanted[key].update(offsets)
        _arena.ensure(wanted)
        return True
    except Exception:  # noqa: BLE001
        return False


def drop_offloaded(block_ids):
    """Forget host copies of blocks that left the prefix cache."""
    global _offload_bytes
    dropped = 0
    for block_id in block_ids:
        entry = _offload_blocks.pop(block_id, None)
        _restore_failures.pop(block_id, None)
        if entry is None:
            continue
        for key, offset in entry['pages']:
            value = _offload_pages.pop((key, offset), None)
            if value is not None:
                _offload_bytes -= value[2]
        dropped += 1
    return dropped


def offload_blocks(block_hashes, budget_bytes=None):
    """Move the given blocks' mapped KV pages to host; the blocks stay cached.

    The caller keeps the block hashes registered, so a later hit lands on the
    same block id and restore_offloaded() puts the bytes back. All-or-nothing:
    a selection over the host budget is refused so the caller can evict instead.
    """
    global _offload_bytes
    if _arena is None or _owners is None or not block_hashes:
        return 0
    if budget_bytes is None:
        budget_bytes = _offload_budget()
    # The per-call budget must be what is left of the host store, not the whole
    # budget again: eight shrink rounds used to grow the store past its cap.
    budget_bytes = max(0, int(budget_bytes) - _offload_bytes)
    if budget_bytes <= 0:
        return 0
    # Pages another live block still needs must stay resident: offloading and
    # unmapping a page that a live block shares would lose that block's KV.
    # The page cannot be split, so a block whose pages touch live pages is
    # skipped whole.
    try:
        layout = _owners.layout
        excluded = [(group, block) for group in layout.groups
                    for block in block_hashes]
        protected = _owners.required_pages_excluding(excluded)
    except Exception as error:  # noqa: BLE001
        # Fail closed: an unknown protection set is not an empty one. Moving
        # the pages now could unmap a page a live request still reads, so skip
        # this round and let the caller retry or evict instead.
        print('KVCACHED_KV_OFFLOAD_SKIP ' + json.dumps(dict(
            reason='protection-unknown', error=repr(error)[:120])), flush=True)
        return 0
    plan = {}
    selected = {}
    for block_id, block_hash in block_hashes.items():
        if block_id in _offload_blocks:
            continue
        pairs = set()
        for key, offsets in _block_pages([block_id]).items():
            for offset in offsets:
                if (key, offset) not in _offload_pages:
                    pairs.add((key, offset))
        if not pairs:
            continue
        if any(offset in protected.get(key, ()) for key, offset in pairs):
            print('KVCACHED_KV_OFFLOAD_SKIP ' + json.dumps(dict(
                block=block_id, reason='co-located-with-live')), flush=True)
            continue
        plan[block_id] = (block_hash, pairs)
        for key, offset in pairs:
            selected.setdefault(key, set()).add(offset)
    if not plan:
        return 0
    saved = _arena.offload_pages(pages=selected, budget_bytes=budget_bytes)
    if saved is None:
        return 0
    moved = 0
    for key, (records, host) in saved.items():
        for offset, host_offset, chunk in records:
            _offload_pages[(key, offset)] = (host, host_offset, chunk)
            moved += chunk
    for block_id, (block_hash, pairs) in plan.items():
        kept = [pair for pair in pairs if pair in _offload_pages]
        if kept:
            _offload_blocks[block_id] = {"hash": block_hash, "pages": kept}
    _offload_bytes += moved
    print('KVCACHED_KV_OFFLOAD_HOST ' + json.dumps(dict(
        blocks=len(_offload_blocks), pages=len(_offload_pages),
        bytes=_offload_bytes, budget=budget_bytes)), flush=True)
    return moved


def restore_offloaded_result(block_hashes):
    """Restore blocks and return a structured result so callers know failures."""
    global _offload_bytes
    restored = 0
    restored_blocks = []
    failed_blocks = {}
    stale_blocks = []
    if not _offload_blocks or not block_hashes:
        return {
            "restored_bytes": 0,
            "restored_blocks": restored_blocks,
            "failed_blocks": failed_blocks,
            "stale_blocks": stale_blocks,
        }
    for block_id, current_hash in list(block_hashes.items()):
        entry = _offload_blocks.get(block_id)
        if entry is None:
            continue
        if entry['hash'] != current_hash:
            drop_offloaded([block_id])
            stale_blocks.append(block_id)
            continue
        pairs = [pair for pair in entry['pages'] if pair in _offload_pages]
        if not pairs:
            drop_offloaded([block_id])
            stale_blocks.append(block_id)
            continue
        # A block can be backed in only some storages. The residency contract
        # validates the whole key set, so absent storages are sent empty and
        # simply map nothing.
        wanted = {key: set() for key in _arena.residency.storages}
        for key, offset in pairs:
            wanted[key].add(offset)
        _restore_stats["attempted"] += 1
        try:
            _arena.ensure(wanted)
        except Exception as error:  # noqa: BLE001
            # Capacity and validation failures are transient: keep the host
            # copy so a later step retries. Dropping it here lost the prefix
            # and made the block read back as zeros.
            attempt = _restore_failures.get(block_id, 0) + 1
            _restore_failures[block_id] = attempt
            failed_bytes = sum(
                _offload_pages[pair][2] for pair in pairs if pair in _offload_pages)
            _restore_stats["failed"] += 1
            _restore_stats["failed_bytes"] += failed_bytes
            err_text = repr(error)[:120]
            failed_blocks[block_id] = err_text
            print('KVCACHED_KV_RESTORE_FAILED ' + json.dumps(dict(
                block=block_id, attempt=attempt, error=err_text)), flush=True)
            continue
        for key, offset in pairs:
            page_entry = _offload_pages.get((key, offset))
            if page_entry is None:
                continue
            host, host_offset, chunk = page_entry
            _arena.raw[key][offset:offset + chunk].copy_(
                host[host_offset:host_offset + chunk])
        for key, offset in pairs:
            page_entry = _offload_pages.pop((key, offset), None)
            if page_entry is not None:
                _offload_bytes -= page_entry[2]
                restored += page_entry[2]
        drop_offloaded([block_id])
        restored_blocks.append(block_id)
        _restore_stats["succeeded"] += 1
    if restored:
        print('KVCACHED_KV_RESTORE_HOST ' + json.dumps(dict(
            bytes=restored, blocks=len(_offload_blocks),
            remaining_bytes=_offload_bytes)), flush=True)
    return {
        "restored_bytes": restored,
        "restored_blocks": restored_blocks,
        "failed_blocks": failed_blocks,
        "stale_blocks": stale_blocks,
    }


def restore_offloaded(block_hashes):
    """Restore blocks whose published hash still matches the stored prefix."""
    return restore_offloaded_result(block_hashes)["restored_bytes"]
