#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Decide when an elastic engine keeps or releases its weights.

The controller lives outside the engines. It only reads vLLM metrics, accepts
intent hints from the agent, and calls the engine's sleep API. It never touches
KV pages or the residency ledger, so plain vLLM and the kvcached worker can use
the same controller.

    python tools/weight_residency_controller.py \
        --engine llm=http://127.0.0.1:8031 \
        --engine vlm=http://127.0.0.1:8040 \
        --sleepable vlm --pressure-from llm \
        --grace-s 30 --hold-s 60 --kv-threshold 0.6

The agent calls ``POST /hint {"target": "vlm"}`` as soon as a tool call is
recognised; the controller wakes the engine before the call is dispatched.
"""

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def resolve_peer_release_file(directory, device_key, explicit_path=None,
                              enabled=False):
    """Opt in to the same per-device handoff path used by worker gates."""
    if explicit_path:
        return explicit_path
    if not enabled:
        return None
    if not device_key or not device_key.strip():
        raise ValueError('--enable-peer-release requires --device-key')
    digest = hashlib.sha1(device_key.strip().encode()).hexdigest()[:12]
    return os.path.join(directory, 'kvcached-native-handoff-%s.json' % digest)


class ShrinkChannel:
    """Ask an engine to release pages before the peer is woken."""

    def __init__(self, directory, device_key, role, target_bytes, timeout_s,
                 free_target_bytes=0):
        digest = hashlib.sha1(device_key.encode()).hexdigest()[:12]
        self.path = os.path.join(directory,
                                 "kvcached-native-shrink-%s.json" % digest)
        self.role = role
        self.target_bytes = int(target_bytes)
        self.timeout_s = float(timeout_s)
        # Device free bytes the peer needs. When set, the engine releases only
        # the deficit instead of evicting down to a fixed mapped ceiling.
        self.free_target_bytes = int(free_target_bytes)

    def request(self, generation):
        payload = dict(ts=time.time(), target=self.role,
                       bytes=self.target_bytes, generation=int(generation))
        if self.free_target_bytes > 0:
            payload["free_bytes"] = self.free_target_bytes
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(temporary, self.path)

    def _read(self, generation):
        try:
            with open(self.path + ".ack", encoding="utf-8") as handle:
                ack = json.load(handle)
        except Exception:
            return None
        if int(ack.get("generation", -1)) != int(generation):
            return None
        free = ack.get("free_bytes")
        return dict(mapped_bytes=int(ack.get("mapped_bytes", 0)),
                    free_bytes=None if free is None else int(free))

    def poll(self, generation):
        """Non-blocking read of the answer for this generation."""
        return self._read(generation)

    def wait(self, generation):
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            ack = self._read(generation)
            if ack is not None:
                return ack
            time.sleep(0.1)
        return None

    def clear(self, generation):
        try:
            with open(self.path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if int(payload.get("generation", -1)) == int(generation):
                os.unlink(self.path)
        except Exception:
            pass


class WakeWindow:
    """Tell the pressure engine to stop growing while the peer wakes.

    The shrink ACK commits the pressure engine to its reported mapped bytes;
    any growth between that answer and the end of the restore would take back
    the room the sleeping engine needs for its weights. The file carries a
    TTL so a crashed controller cannot freeze the engine forever.
    """

    def __init__(self, directory, device_key, ttl_s=60.0):
        digest = hashlib.sha1(device_key.encode()).hexdigest()[:12]
        self.path = os.path.join(directory,
                                 "kvcached-native-wake-%s.json" % digest)
        self.ttl_s = float(ttl_s)

    def begin(self):
        payload = dict(ts=time.time(), ttl_s=self.ttl_s)
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(temporary, self.path)

    def end(self):
        try:
            os.unlink(self.path)
        except Exception:
            pass


def should_sleep(*, now, last_use, hold_until, grace_s, hold_s,
                 running, kv_usage, kv_threshold, sleeping,
                 capacity_waiting=0, waiting=0):
    """Whether a sleepable engine may release its weights now."""
    if sleeping:
        return False
    if running > 0:
        return False
    # A queued request is work the engine has already accepted; sleeping now
    # would strand it until the next hint.
    if waiting > 0:
        return False
    if now < last_use + grace_s:
        return False
    if now < hold_until or now < last_use + hold_s:
        return False
    # Cached blocks count as free in vLLM's kv_cache_usage_perc, so a pool
    # held by prefix cache reports near zero while idle. Requests waiting on
    # kvcached capacity are the direct signal that the peer's memory is
    # wanted; keep the usage threshold for the cases where admission has not
    # started denying yet.
    return capacity_waiting > 0 or kv_usage >= kv_threshold


class Engine:
    def __init__(self, name, base, sleepable=False):
        self.name = name
        self.base = base.rstrip("/")
        self.sleepable = sleepable
        self._model = None

    def _open(self, path, timeout, method="GET", body=None):
        if body is None:
            data = None
        elif isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        else:
            data = json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data,
                                         method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        return urllib.request.urlopen(request, timeout=timeout)

    def post(self, path, timeout=300):
        start = time.monotonic()
        with self._open(path, timeout, method="POST", body=b"") as response:
            body = response.read().decode()
        return round(time.monotonic() - start, 3), body

    def metrics(self):
        with self._open("/metrics", 10) as response:
            text = response.read().decode()
        values = {}
        for line in text.splitlines():
            if line.startswith("#") or " " not in line:
                continue
            name, raw = line.rsplit(" ", 1)
            if name.startswith("vllm:kv_cache_usage_perc"):
                values["kv_usage"] = float(raw)
            elif name.startswith("vllm:num_requests_running"):
                values["running"] = float(raw)
            elif (name.startswith("vllm:num_requests_waiting_by_reason")
                  and "capacity" in name):
                values["capacity_waiting"] = float(raw)
            elif name.startswith("vllm:num_requests_waiting{"):
                values["waiting"] = float(raw)
        return values

    def is_sleeping(self):
        with self._open("/is_sleeping", 10) as response:
            return bool(json.loads(response.read()).get("is_sleeping"))

    def model_name(self):
        if self._model is None:
            with self._open("/v1/models", 10) as response:
                payload = json.loads(response.read().decode())
            self._model = payload["data"][0]["id"]
        return self._model

    def poke(self, timeout=120):
        """Run one trivial request so an idle engine takes a scheduling step.

        vLLM's core loop blocks on its input queue when it has no work, so a
        shrink request left in the handoff file is only read when the next
        step is scheduled. Sending a one-token request is the cheapest way to
        make the engine walk its idle branch and answer the handoff.
        """
        body = {"model": self.model_name(), "max_tokens": 1, "temperature": 0,
                "messages": [{"role": "user", "content": "handoff"}]}
        with self._open("/v1/chat/completions", timeout, method="POST",
                        body=body) as response:
            response.read()


class Controller:
    def __init__(self, engines, pressure_from, grace_s, hold_s, kv_threshold,
                 dry_run=False, shrink=None, wake=None, wake_need_bytes=0,
                 wake_retry_s=300.0, wake_wait_s=120.0, wake_defer_s=None,
                 peer_release_file=None, peer_release_ttl_s=30.0):
        self.engines = {engine.name: engine for engine in engines}
        self.pressure_from = pressure_from
        self.grace_s = grace_s
        self.hold_s = hold_s
        # Adaptive hold: a sleep undone within hold_dense means the peer is in
        # a busy period, so double the hold (capped); two consecutive long
        # sleeps decay it back toward the floor.
        self.adaptive_hold = os.getenv('KVCACHED_ADAPTIVE_HOLD') == '1'
        try:
            self.hold_min = float(os.getenv('KVCACHED_HOLD_MIN_S', '3'))
            self.hold_max = float(os.getenv('KVCACHED_HOLD_MAX_S', '20'))
            self.hold_dense = float(os.getenv('KVCACHED_HOLD_DENSE_S', '10'))
            self.hold_sparse = float(os.getenv('KVCACHED_HOLD_SPARSE_S', '60'))
        except ValueError:
            self.adaptive_hold = False
            self.hold_min = self.hold_max = 3.0
            self.hold_dense = self.hold_sparse = 0.0
        self.hold_by_target = {
            name: (self.hold_min if self.adaptive_hold else hold_s)
            for name in self.engines}
        self.last_sleep = {}
        self.sparse_streak = {}
        self.kv_threshold = kv_threshold
        self.dry_run = dry_run
        self.shrink = shrink
        self.wake = wake
        # Device free bytes the sleeping peer needs to restore. Zero disables
        # the check; the ACK's free figure is always logged either way.
        self.wake_need_bytes = int(wake_need_bytes)
        # How long a shrink generation may stay unanswered before the hint is
        # abandoned. The peer stays asleep; a request is safer to fail than an
        # engine is to kill with an OOM during restore.
        self.wake_retry_s = float(wake_retry_s)
        # How long a client hint may wait for its peer to be awake. The media
        # request is already in flight, so failing fast just strands it.
        self.wake_wait_s = float(wake_wait_s)
        self.pending = {}        # target -> shrink generation
        self.pending_since = {}  # target -> monotonic start
        self._waking = set()     # targets with a wake flow in flight
        self._sleeping_inflight = set()
        self.defer_until = {}    # target -> monotonic backoff after a deferral
        if wake_defer_s is None:
            try:
                self.wake_defer_s = float(os.getenv(
                    'KVCACHED_WAKE_DEFER_S', '5'))
            except ValueError:
                self.wake_defer_s = 5.0
        else:
            self.wake_defer_s = float(wake_defer_s)
        self.lock = threading.Lock()
        # Short micro-batch: hints that arrive inside the same window share one
        # wake. Zero keeps the immediate-wake behaviour.
        try:
            self._hint_batch_s = max(0.0, float(os.getenv(
                'KVCACHED_HINT_BATCH_S', '0')))
        except ValueError:
            self._hint_batch_s = 0.0
        self._hint_batch_first = {}
        self.peer_release_file = peer_release_file
        self.peer_release_ttl_s = float(peer_release_ttl_s)
        self._last_peer_nudge = {}
        self.last_use = {name: time.monotonic() for name in self.engines}
        self.hold_until = {name: 0.0 for name in self.engines}
        self.sleeping = {name: False for name in self.engines}
        # vLLM only exports kv_cache_usage_perc on steps that schedule work, so
        # an idle engine has no sample. Cached prefix blocks still occupy the
        # pool meanwhile, so keep the last observation rather than read zero
        # and wake a peer into memory the pressure engine still holds.
        self.kv_usage = 0.0

    def log(self, event, **fields):
        print(json.dumps(dict(ts=round(time.time(), 3), event=event,
                              **fields), ensure_ascii=False), flush=True)

    def _nudge(self, engine):
        try:
            engine.poke()
        except Exception as error:  # noqa: BLE001
            self.log("nudge-failed", engine=engine.name,
                     error=repr(error)[:160])

    def _service_peer_release(self):
        """Give an idle, awake peer a scheduling step to release cold KV."""
        if not self.peer_release_file:
            return
        try:
            with open(self.peer_release_file, encoding='utf-8') as handle:
                request = json.load(handle)
            source = request.get('source_role')
            age = time.time() - float(request.get('ts', 0))
        except (OSError, ValueError, TypeError, AttributeError):
            return
        if source not in self.engines or age > self.peer_release_ttl_s:
            return
        for name, engine in self.engines.items():
            if name == source:
                continue
            now = time.monotonic()
            if now - self._last_peer_nudge.get(name, float('-inf')) < 1.0:
                continue
            try:
                metrics = engine.metrics()
                if (metrics.get('running', 0) > 0
                        or metrics.get('waiting', 0) > 0
                        or engine.is_sleeping()):
                    continue
                self._last_peer_nudge[name] = now
                if self.dry_run:
                    self.log('peer-nudge-dry-run', source=source, target=name)
                    continue
                started = time.monotonic()
                engine.poke(timeout=10)
                self.log('peer-nudge', source=source, target=name,
                         seconds=round(time.monotonic() - started, 3))
            except Exception as error:  # noqa: BLE001
                self.log('peer-nudge-failed', source=source, target=name,
                         error=repr(error)[:160])

    def hint(self, target, timeout_s=None):
        """Wake a sleeping peer before the request that needs it arrives.

        The client has already sent (or is about to send) its request, so a
        slow shrink must not become a 400: keep retrying until the peer is
        awake or the wait budget runs out.
        """
        engine = self.engines.get(target)
        if engine is None or not engine.sleepable:
            self.log("hint-ignored", target=target)
            return False
        if getattr(self, '_hint_batch_s', 0.0) > 0.0:
            # Hold this hint for the remaining micro-batch window so nearby
            # media requests share one shrink/wake cycle. The wait is bounded
            # by the window and does not change the wake deadline below.
            with self.lock:
                now = time.monotonic()
                first = self._hint_batch_first.get(target, now)
                self._hint_batch_first[target] = first
                wait_s = first + self._hint_batch_s - now
            if wait_s > 0:
                time.sleep(wait_s)
            with self.lock:
                self._hint_batch_first.pop(target, None)
        deadline = time.monotonic() + (self.wake_wait_s if timeout_s is None
                                       else timeout_s)
        while True:
            result = self._hint_once(target)
            if result is not None:
                return result
            if time.monotonic() >= deadline:
                self.log("wake-timeout", target=target)
                return False
            time.sleep(0.2)

    def _hint_once(self, target):
        """One wake attempt: True awake, False gave up, None retry later."""
        engine = self.engines[target]
        with self.lock:
            now = time.monotonic()
            self.last_use[target] = now
            if target in self._sleeping_inflight:
                # Do not acknowledge a hint while a previously chosen sleep
                # can still pause/offload the engine after this check.
                return None
            sleeping = self.sleeping[target]
            if not sleeping:
                # The engine may have been put to sleep by another client.
                try:
                    sleeping = engine.is_sleeping()
                except Exception:  # noqa: BLE001
                    sleeping = False
            if sleeping:
                # A deferred hint is retried by the tick loop, which reads this
                # flag to decide whether the peer is still asleep.
                self.sleeping[target] = True
                if time.monotonic() < self.defer_until.get(target, 0.0):
                    return None
            else:
                self.defer_until.pop(target, None)
                # Hold from the moment the engine is actually awake: a slow
                # shrink or restore must not eat the window that protects the
                # request the hint was sent for.
                self.hold_until[target] = (
                    time.monotonic() + self._hold_for(target))
                return True
            if target in self._waking:
                return None
            self._waking.add(target)
        try:
            return self._wake_locked(target, engine)
        finally:
            with self.lock:
                self._waking.discard(target)

    def _hold_for(self, target):
        return self.hold_by_target.get(target, self.hold_s)

    def _adapt_hold(self, target):
        if not self.adaptive_hold:
            return
        now = time.monotonic()
        slept = now - self.last_sleep.get(target, now)
        current = self.hold_by_target.get(target, self.hold_min)
        if slept < self.hold_dense:
            self.hold_by_target[target] = min(self.hold_max, current * 2)
            self.sparse_streak[target] = 0
        elif slept > self.hold_sparse:
            streak = self.sparse_streak.get(target, 0) + 1
            self.sparse_streak[target] = streak
            if streak >= 2:
                self.hold_by_target[target] = max(self.hold_min,
                                                  current / 2)
                self.sparse_streak[target] = 0
        self.log('hold-adaptive', target=target, slept_s=round(slept, 1),
                 hold_s=round(self.hold_by_target[target], 1))

    def _wake_locked(self, target, engine):
        """Shrink, gate, restore; the caller owns the per-target wake slot."""
        generation = None
        if self.shrink is not None and not self.dry_run:
            # The peer's weights need room; ask the pressure engine to release
            # before waking it. A generation stays pending until it is
            # answered: resending would restart the (multi-second) offload the
            # engine is already doing.
            with self.lock:
                generation = self.pending.get(target)
                fresh = generation is None
                if fresh:
                    generation = int(time.time() * 1000)
                    self.pending[target] = generation
                    self.pending_since[target] = time.monotonic()
            try:
                if fresh:
                    self.shrink.request(generation)
                    pressure = self.engines.get(self.pressure_from)
                    if pressure is not None:
                        # An idle vLLM blocks on its input queue, so the request
                        # file would sit unread until the next step; nudge it
                        # off the hot path.
                        threading.Thread(
                            target=self._nudge, args=(pressure,),
                            name="handoff-nudge", daemon=True).start()
                ack = self.shrink.poll(generation)
                if ack is None:
                    ack = self.shrink.wait(generation)
            except Exception as error:  # noqa: BLE001
                with self.lock:
                    self.pending.pop(target, None)
                    self.pending_since.pop(target, None)
                self.log("shrink-failed", error=repr(error)[:160])
                return False
            if ack is None:
                # Waking without the ACK is how a sleeping engine died with
                # 207001: the pressure engine still held its pages when the
                # restore started. Keep the generation pending and retry.
                self.log("shrink-pending", target=target,
                         generation=generation)
                return None
            free = ack["free_bytes"]
            if (self.wake_need_bytes > 0 and free is not None
                    and free < self.wake_need_bytes):
                # The ACK is honest but the device cannot hold the peer: a
                # waking engine would die with 207001. Drop this generation so
                # the next attempt asks for a fresh shrink, and wait out the
                # backoff instead of hammering the offload path.
                self.log("wake-deferred", target=target,
                         generation=generation, free_bytes=free,
                         need_bytes=self.wake_need_bytes,
                         mapped_bytes=ack["mapped_bytes"])
                with self.lock:
                    self.pending.pop(target, None)
                    self.pending_since.pop(target, None)
                    self.defer_until[target] = (time.monotonic()
                                                + self.wake_defer_s)
                if generation is not None:
                    self.shrink.clear(generation)
                return None
            self.log("shrink", target=target, generation=generation,
                     mapped_bytes=ack["mapped_bytes"], free_bytes=free,
                     target_bytes=self.shrink.target_bytes)
            with self.lock:
                self.pending.pop(target, None)
                self.pending_since.pop(target, None)
        if self.dry_run:
            self.log("wake-dry-run", target=target)
        else:
            # The ACK promised the peer room; keep the pressure engine from
            # growing into it while the weights are restored.
            if self.wake is not None:
                try:
                    self.wake.begin()
                except Exception as error:  # noqa: BLE001
                    self.log("wake-window-failed", error=repr(error)[:160])
            try:
                seconds, _ = engine.post("/wake_up")
                self.log("wake", target=target, seconds=seconds)
            except Exception as error:  # noqa: BLE001
                with self.lock:
                    self.pending.pop(target, None)
                    self.pending_since.pop(target, None)
                if generation is not None:
                    # Release the pressure engine's shrink hold: the peer is
                    # not waking, so there is no room to protect.
                    self.shrink.clear(generation)
                self.log("wake-failed", target=target,
                         error=repr(error)[:160])
                return False
            finally:
                if self.wake is not None:
                    # Async wakes return before the H2D copies finish; closing
                    # the window immediately lets the peer grow back into the
                    # room the restore still needs.
                    try:
                        linger = float(os.getenv(
                            'KVCACHED_WAKE_END_LINGER_S', '0'))
                    except ValueError:
                        linger = 0.0
                    if linger > 0:
                        time.sleep(linger)
                    self.wake.end()
        if generation is not None:
            self.shrink.clear(generation)
        with self.lock:
            self.sleeping[target] = False
            self.defer_until.pop(target, None)
            # Apply the new hold to this wake, not only the next one. The
            # hint's last_use may already be old after a slow shrink/restore.
            self._adapt_hold(target)
            self.hold_until[target] = (
                time.monotonic() + self._hold_for(target))
        return True

    def _retry_pending(self):
        """Finish a hint whose shrink ACK had not arrived yet.

        Only called when the ACK is present or the wait has to be abandoned,
        so the tick loop never blocks on a multi-second offload.
        """
        now = time.monotonic()
        for target in list(self.pending):
            generation = self.pending.get(target)
            if generation is None:
                continue
            if not self.sleeping.get(target):
                self.pending.pop(target, None)
                self.pending_since.pop(target, None)
                continue
            ack = None
            if self.shrink is not None:
                try:
                    ack = self.shrink.poll(generation)
                except Exception:  # noqa: BLE001
                    ack = None
            if ack is not None:
                try:
                    # One attempt only: the tick loop must not block on the
                    # restore, which the HTTP hint path would.
                    self._hint_once(target)
                except Exception as error:  # noqa: BLE001
                    self.log("wake-retry-failed", target=target,
                             error=repr(error)[:160])
                continue
            since = self.pending_since.get(target, now)
            if now - since > self.wake_retry_s:
                self.pending.pop(target, None)
                self.pending_since.pop(target, None)
                self.log("wake-abandoned", target=target,
                         generation=generation, waited_s=round(now - since, 1))

    def tick(self):
        self._retry_pending()
        self._service_peer_release()
        try:
            metrics = self.engines[self.pressure_from].metrics()
        except Exception as error:  # noqa: BLE001
            self.log("metrics-failed", error=repr(error)[:160])
            return
        if "kv_usage" in metrics:
            self.kv_usage = metrics["kv_usage"]
        kv_usage = self.kv_usage
        capacity_waiting = metrics.get("capacity_waiting", 0.0)
        for name, engine in self.engines.items():
            if not engine.sleepable:
                continue
            try:
                own = engine.metrics()
            except Exception as error:  # noqa: BLE001
                self.log("sleep-metrics-failed", target=name,
                         error=repr(error)[:160])
                continue
            if "running" not in own:
                # An unavailable activity sample is not evidence of idleness.
                self.log("sleep-metrics-unavailable", target=name)
                continue
            running = int(own.get("running", 0))
            waiting = int(own.get("waiting", 0))
            with self.lock:
                now = time.monotonic()
                sleeping = self.sleeping[name]
                if running > 0 or waiting > 0:
                    # Activity also refreshes the window: the engine must then
                    # be idle for hold_s before it may sleep again, which
                    # keeps a burst of media calls inside one wake.
                    self.last_use[name] = now
                last_use = self.last_use[name]
                hold_until = self.hold_until[name]
            if not sleeping:
                # Another client may have slept it, or a previous wake failed;
                # the engine is the authority on its own state.
                try:
                    sleeping = engine.is_sleeping()
                except Exception:  # noqa: BLE001
                    sleeping = False
                if sleeping:
                    with self.lock:
                        self.sleeping[name] = True
            if sleeping and (running > 0 or waiting > 0):
                # Work reached the engine without (or racing) a hint: waking
                # is the only way it can finish, so undo the sleep.
                self.log("wake-queued", target=name, running=running,
                         waiting=waiting)
                self.hint(name)
                continue
            if not should_sleep(now=now, last_use=last_use,
                                hold_until=hold_until, grace_s=self.grace_s,
                                hold_s=self._hold_for(name),
                                running=running,
                                kv_usage=kv_usage,
                                kv_threshold=self.kv_threshold,
                                sleeping=sleeping,
                                capacity_waiting=capacity_waiting,
                                waiting=waiting):
                continue
            if self.dry_run:
                self.log("sleep-dry-run", target=name, kv_usage=kv_usage,
                         capacity_waiting=capacity_waiting)
                continue
            with self.lock:
                # A hint may have arrived since the metrics/idle snapshot.
                if (name in self._waking
                        or name in self._sleeping_inflight
                        or not should_sleep(
                            now=time.monotonic(), last_use=self.last_use[name],
                            hold_until=self.hold_until[name],
                            grace_s=self.grace_s, hold_s=self._hold_for(name),
                            running=running, waiting=waiting,
                            kv_usage=kv_usage, kv_threshold=self.kv_threshold,
                            sleeping=self.sleeping[name],
                            capacity_waiting=capacity_waiting)):
                    continue
                self._sleeping_inflight.add(name)
            try:
                # Metrics cannot exclude a request entering immediately after
                # the idle sample. Drain it rather than abort its response.
                seconds, _ = engine.post("/sleep?level=1&mode=wait")
                self.log("sleep", target=name, seconds=seconds,
                         mode="wait",
                         kv_usage=kv_usage,
                         capacity_waiting=capacity_waiting)
                with self.lock:
                    self.sleeping[name] = True
                    self.last_sleep[name] = time.monotonic()
            except Exception as error:  # noqa: BLE001
                self.log("sleep-failed", target=name,
                         error=repr(error)[:160])
            finally:
                with self.lock:
                    self._sleeping_inflight.discard(name)


def make_handler(controller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _reply(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/status":
                with controller.lock:
                    self._reply(200, dict(
                        sleepable={name: controller.sleeping[name]
                                   for name, engine in
                                   controller.engines.items()
                                   if engine.sleepable},
                        last_use=controller.last_use,
                        hold_until=controller.hold_until))
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/hint":
                self._reply(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                payload = {}
            target = payload.get("target")
            if not isinstance(target, str):
                self._reply(400, {"error": "target required"})
                return
            ok = controller.hint(target)
            self._reply(200 if ok else 400, {"target": target, "ok": ok})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", action="append", required=True,
                        metavar="NAME=URL")
    parser.add_argument("--sleepable", action="append", default=[])
    parser.add_argument("--pressure-from", required=False)
    parser.add_argument("--listen", default="127.0.0.1:8070")
    parser.add_argument("--grace-s", type=float, default=30.0)
    parser.add_argument("--hold-s", type=float, default=60.0)
    parser.add_argument("--kv-threshold", type=float, default=0.6)
    parser.add_argument("--tick-s", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--peer-release-file", default=None,
                        help="explicit peer-release JSON; overrides the derived path")
    parser.add_argument("--enable-peer-release", action="store_true",
                        help="derive peer-release JSON from --handoff-dir and --device-key")
    parser.add_argument("--peer-release-ttl-s", type=float, default=30.0)
    parser.add_argument("--handoff-dir", default="/dev/shm")
    parser.add_argument("--device-key", default=None,
                        help="physical device id from KVCACHED_GENERIC_LAYOUT")
    parser.add_argument("--shrink-role", default=None,
                        help="engine role asked to release before a wake")
    parser.add_argument("--shrink-target-bytes", type=int,
                        default=12 * 1024**3)
    parser.add_argument("--shrink-timeout-s", type=float, default=5.0)
    parser.add_argument("--wake-need-bytes", type=int, default=0,
                        help="device free bytes the sleeping peer needs; "
                             "0 disables the check (the ACK figure is logged)")
    parser.add_argument("--wake-retry-s", type=float, default=300.0,
                        help="how long a hint waits for an unanswered shrink "
                             "before it is abandoned")
    parser.add_argument("--wake-wait-s", type=float, default=120.0,
                        help="how long an API hint blocks until the peer is "
                             "awake (the request is already in flight)")
    parser.add_argument("--wake-defer-s", type=float, default=None,
                        help="backoff after a wake is deferred for lack of "
                             "device room (default 5 s)")
    parser.add_argument("--wake-window-s", type=float, default=60.0,
                        help="how long growth pauses while the peer wakes")
    args = parser.parse_args()
    if args.device_key is not None:
        args.device_key = args.device_key.strip()
    try:
        peer_release_file = resolve_peer_release_file(
            args.handoff_dir, args.device_key, args.peer_release_file,
            args.enable_peer_release)
    except ValueError as error:
        parser.error(str(error))

    engines = []
    by_name = {}
    for item in args.engine:
        name, _, base = item.partition("=")
        if not name or not base:
            raise SystemExit("engine must be NAME=URL")
        engine = Engine(name, base, sleepable=name in args.sleepable)
        engines.append(engine)
        by_name[name] = engine
    if not by_name:
        raise SystemExit("at least one engine is required")
    pressure_from = args.pressure_from or engines[0].name
    if pressure_from not in by_name:
        raise SystemExit("pressure-from names an unknown engine")

    shrink = None
    wake = None
    if args.shrink_role and args.device_key:
        shrink = ShrinkChannel(args.handoff_dir, args.device_key,
                               args.shrink_role, args.shrink_target_bytes,
                               args.shrink_timeout_s,
                               free_target_bytes=args.wake_need_bytes)
        wake = WakeWindow(args.handoff_dir, args.device_key,
                          args.wake_window_s)
    elif args.shrink_role and not args.device_key:
        raise SystemExit("shrink-role requires --device-key")
    controller = Controller(engines, pressure_from, args.grace_s, args.hold_s,
                            args.kv_threshold, dry_run=args.dry_run,
                            shrink=shrink, wake=wake,
                            wake_need_bytes=args.wake_need_bytes,
                            wake_retry_s=args.wake_retry_s,
                            wake_wait_s=args.wake_wait_s,
                            wake_defer_s=args.wake_defer_s,
                            peer_release_file=peer_release_file,
                            peer_release_ttl_s=args.peer_release_ttl_s)
    host, _, port = args.listen.partition(":")
    server = ThreadingHTTPServer((host or "127.0.0.1", int(port)),
                                 make_handler(controller))

    def loop():
        while True:
            controller.tick()
            time.sleep(max(0.2, args.tick_s))

    threading.Thread(target=loop, name="controller", daemon=True).start()
    print(json.dumps(dict(event="listen", address=args.listen,
                          sleepable=args.sleepable,
                          pressure_from=pressure_from)), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
