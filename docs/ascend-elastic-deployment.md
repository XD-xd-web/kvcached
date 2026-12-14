# Ascend elastic residency deployment — suggested configuration

Deployment dated 2026-11-20, gate and tensor-parallel notes added 2026-11-23;
measured on the `feat/ascend-elastic-residency` branch. Only newly created,
fixed-commit personal test services were used.

This page records the exact configuration behind the 36-trace measurement and
why each switch is set that way. It is a deployment note, not a claim that the
configuration is universal. Two layouts were measured: one LLM and one VLM on
one card at tensor parallel 1 (36 traces), and each engine at tensor parallel
2 on its own card pair (6 traces).

## Topology

| Item | Value |
|---|---|
| Host | `10.83.185.115`, container `zzy-a5-native` (root) |
| Device | Ascend 950DT, 96 GB HBM, physical card 7 (`ASCEND_RT_VISIBLE_DEVICES=7`) |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post4 |
| vLLM | 0.31.0.dev0+gc4df37df |
| Model | `/models/Qwen3.8-27B-w8a8-mxfp8` (hybrid GDN + vision tower) |
| LLM service | `127.0.0.1:8031`, elastic gate (no capacity admission) |
| VLM service | `127.0.0.1:8030`, elastic gate (no capacity admission) |

Both services load a full copy of the model, so one card holds two weight
copies (~72 GB) and the shared KV budget is what remains. That is why every
control below is about KV headroom rather than weights. At tensor parallel 2
each engine owns a card pair instead: weights halve per card and the measured
per-rank KV pool grows from 12.27 GiB to 29.94 GiB.

## Why the gate replaces the capacity hot path

The capacity protocol (prepare-before-allocate over all candidates plus a
shared budget sampled against mapped bytes) is safe but expensive on a hot
path: every step whose owner set changed ran a physical transition (fence,
reclaim, ensure). The 36-trace baseline produced 485 `CAPACITY_RELIEF` events
and 4987.7 s, and the step profile showed `transition` at 12–25% of wall time
even after the admission RPC was removed.

The gate keeps the elastic mapping and moves retirement off the decode path:

- a decode step only maps the pages it requires (`arena.ensure(required)`);
- unowned pages are retired at an **empty scheduling point**, where the fence
  is free;
- cold prefix blocks are evicted only **after** a rank reports pressure, never
  on the assumption of it, because their pages stay owned until evicted and
  each eviction costs a recompute later;
- near the budget wall the scheduler also evicts cold prefixes without an idle
  point, and the worker's first capacity rejection runs one synchronous
  transition so those pages are really released before it retries;
- with tensor parallel > 1 the scheduler samples per-rank pressure on a slow
  heartbeat while busy (`KVCACHED_NATIVE_GATE_PROBE_EPOCHS`) instead of
  fencing, and retires only at empty steps.

The gate must be registered **after** reshape publishes the owner table;
registering before it captured `None` and made every idle retirement a silent
no-op that still reported success.

Both engines use the same gate. Running the VLM under capacity admission was
measured and rejected: its video requests were rejected repeatedly against a
small pool and hit the client timeout (six `vlm HTTP 0` events in one run),
which extended the slowest traces to ~3000 s.

## Environment variables

Shared by both services (`_env.sh`):

| Variable | Value | Meaning |
|---|---|---|
| `PYTHONPATH` | extracted source tree | Run the branch without installing |
| `ASCEND_RT_VISIBLE_DEVICES` | `7` | Pin the card |
| `KVCACHED_NATIVE_CAPACITY` | `0` | Base value; overridden per service below |
| `KVCACHED_NATIVE_LAZY_STORAGE` | `1` | Sparse physical mapping independent of admission |
| `KVCACHED_NATIVE_RETIRE_ASYNC` | `0` | Keep asynchronous retirement off (see Known issues) |
| `KVCACHED_NATIVE_PIPELINE_PREPARE` | `0` | Cross-step speculative prepare stays off |
| `KVCACHED_NATIVE_STEP_GRANTS` | `1` | Only used when capacity admission is on |
| `KVCACHED_NATIVE_SPARE_BYTES` | `0` | No spare page retention |
| `KVCACHED_NATIVE_PROFILE` | `1` | Per-stage timing in the worker profile |
| `KVCACHED_NATIVE_GATE` | `1` | Map-only steps, idle/pressure retirement |
| `KVCACHED_NATIVE_ENSURE_WAIT_S` | `60` | Bound on waiting for a peer-held budget |
| `KVCACHED_NATIVE_IDLE_RECLAIM_UTILIZATION` | `0.75` | Ledger fraction that starts idle retirement |
| `KVCACHED_NATIVE_IDLE_PREFIX_EVICT` | `8` | Cold prefix blocks evicted per idle/pressure point |
| `KVCACHED_NATIVE_GATE_PROBE_EPOCHS` | `16` | Busy-step period for the pressure-only probe (TP > 1) |
| `KVCACHED_GPU_UTILIZATION` | `0.97` | Fraction of the device the KV ledger may use; the rest is driver headroom (default `0.95`) |
| `KVCACHED_NATIVE_VALUE_EVICT` | `0` | Experimental: order cached prefixes by time since last use |
| `KVCACHED_NATIVE_PREFIX_TAU_S` | `600` | Decay constant used when value eviction is on |
| `KVCACHED_NATIVE_PREFIX_FLOOR_BLOCKS` | `0` | Cached blocks pressure must never evict below |
| `KVCACHED_NATIVE_HANDOFF_EVICT` | `64` | Blocks evicted when the peer asks for a page release |
| `KVCACHED_NATIVE_HANDOFF_TTL_S` | `30` | Lifetime of a handoff request |
| `KVCACHED_NATIVE_ALLOW_SLEEP` | `0` | Opt-in: let the worker coexist with vLLM sleep mode |

LLM only (`_llm.sh`):

| Variable | Value | Meaning |
|---|---|---|
| `KVCACHED_NATIVE_CAPACITY` | `0` | Elastic: no scheduler-side admission |
| `KVCACHED_NATIVE_LAZY_STORAGE` | `1` | Reserve the pool, map pages on demand |
VLM only (`_vlm.sh`):

| Variable | Value | Meaning |
|---|---|---|
| `KVCACHED_NATIVE_CAPACITY` | `0` | Same gate as the LLM |
| `KVCACHED_NATIVE_LAZY_STORAGE` | `1` | Sparse backing under the gate |

`KVCACHED_NATIVE_EXEC_RECLAIM_UTILIZATION` and
`KVCACHED_NATIVE_ELASTIC_WAIT_S` remain set in the LLM script for the
non-gated path; with the gate installed the map-only branch runs instead.

Knobs that exist but stay at defaults in this deployment:
`KVCACHED_NATIVE_RETIRE_UTILIZATION=0.95`,
`KVCACHED_NATIVE_RETIRE_TARGET=0.7`, `KVCACHED_NATIVE_RETIRE_GRACE_S=3`,
`KVCACHED_NATIVE_RETIRE_BATCH_BYTES=4MiB`,
`KVCACHED_NATIVE_RETIRE_INTERVAL_S=0.5`, `KVCACHED_NATIVE_IDLE_RECLAIM_S=2`.

## Launch commands

LLM:

```bash
source /opt/a5-sdk/set_env.sh
export KVCACHED_NATIVE_CAPACITY=0
export KVCACHED_NATIVE_LAZY_STORAGE=1
export KVCACHED_NATIVE_EXEC_RECLAIM_UTILIZATION=0.70
export KVCACHED_NATIVE_ELASTIC_WAIT_S=60
export KVCACHED_NATIVE_GATE=1
/opt/a5-python/bin/vllm serve /models/Qwen3.8-27B-w8a8-mxfp8 \
  --served-model-name qwen3.8 --host 127.0.0.1 --port 8031 \
  --tensor-parallel-size 1 --data-parallel-size 1 --quantization ascend --dtype auto \
  --max-model-len 49152 --max-num-seqs 32 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.543 --enable-prefix-caching \
  --distributed-executor-backend kvcached.integration.vllm.native_executor.NativeCapacityUniProcExecutor \
  --limit-mm-per-prompt '{"image": 32, "video": 4}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding": false}' \
  --worker-cls kvcached.integration.vllm.ascend_generic_worker.NativeElasticWorker \
  --scheduler-cls kvcached.integration.vllm.native_scheduler.NativeResidencyScheduler \
  --no-async-scheduling
```

VLM:

```bash
source /opt/a5-sdk/set_env.sh
export KVCACHED_NATIVE_CAPACITY=0
export KVCACHED_NATIVE_LAZY_STORAGE=1
export KVCACHED_NATIVE_GATE=1
/opt/a5-python/bin/vllm serve /models/Qwen3.8-27B-w8a8-mxfp8 \
  --served-model-name qwen3.8 --host 127.0.0.1 --port 8030 \
  --tensor-parallel-size 1 --data-parallel-size 1 --quantization ascend --dtype auto \
  --max-model-len 18432 --max-num-seqs 16 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.435 --kv-cache-memory-bytes 2040109465 --enable-prefix-caching \
  --distributed-executor-backend kvcached.integration.vllm.native_executor.NativeCapacityUniProcExecutor \
  --limit-mm-per-prompt '{"image": 32, "video": 4}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding": false}' \
  --worker-cls kvcached.integration.vllm.ascend_generic_worker.NativeElasticWorker \
  --scheduler-cls kvcached.integration.vllm.native_scheduler.NativeResidencyScheduler \
  --no-async-scheduling
```

`NativeCapacityUniProcExecutor` is used for TP1 even in elastic mode: it is
the in-process executor, so no worker IPC is paid for the single rank.

## Startup behavior

Both warm up with a dummy batch, and sparse mapping makes that batch resident.
The worker therefore retires the warm-up set at the end of
`compile_or_warm_up_model`:

```
KVCACHED_NATIVE_STARTUP_RECLAIM {"rank": 0, "mapped_bytes": 0}
```

Without that step the second engine measured a 1.1 GiB KV pool (it needs at
least 1.48 GiB for the 18432-token VLM context) and refused to start. With it
the service order no longer matters; this deployment still starts the LLM
first.

Expected steady state: LLM pool ≈ 12.27 GiB, VLM pool ≈ 2.23–2.36 GiB.

## Replay configuration

| Item | Value |
|---|---|
| Traces | `traces/e5b_dual49`, 36 traces |
| Concurrency / jitter | 6 / 20 s |
| Sampling | `temperature=1.0, top_k=20, top_p=0.95` |
| Output length | fixed to the trace's `output_tokens` |
| Media routing | images as `image_url` + `data:image/jpeg`, videos as `video_url` + `data:video/mp4` |

## Measured results

Tensor parallel 1, both engines on one card:

| Run | Total wall | Median | Max | ok / failed | Relief | Idle reclaim |
|---|---|---|---|---|---|---|
| Capacity baseline (both engines) | 4987.7 s | 522.6 s | — | 497 / 5 | 485 | none |
| Elastic, no gate | 4904.7 s | 272 s | 3096 s | 491 / 11 | 1 | none |
| Gate before the registration fix | 2887.2 s | 293 s | 968 s | 497 / 5 | 0 | dead (0 B) |
| **Gate, registration fixed** | **2926.3 s** | **296.8 s** | 999.6 s | **497 / 5** | 23 | **5 events, 52.5 GB** |
| Reference: the previous personal branch | 2835.1 s | 287 s | 949 s | 497 / 5 | 8 | — |

The five failures are `task_159`'s known VLM HTTP 400s in every run.

Before the registration fix the gate was installed before reshape published the
owner table, so idle retirement always returned 0: the scheduler could only see
the ledger staying tight and evicted cold prefixes at every empty step without
ever releasing a page. The fixed run does retire (five idle points returned
about 52.5 GB to the device) and costs about 0.5 % of wall in map/unmap
(`transition` 15.5 s, `map` 18.4 s accumulated on the LLM); the total lands
within 1.4 % of the pre-fix run and within 3.2 % of the reference, which is the
same order as run-to-run variance on this host. The relief count rises from 0 to
23 (4 LLM, 19 VLM) because a reclaimed ledger now genuinely frees memory that
the peer has to discover through its next budget sample.

Tensor parallel 2, each engine on its own card pair (LLM cards 4,5 / VLM
cards 6,7), 6 traces:

| Run | Total wall | Median | Max | ok / failed | Server down |
|---|---|---|---|---|---|
| TP1, same configuration | 883–891 s | ~220 s | 882 s | 67 / 0 | no |
| TP2 before the fix | 899.5 s | 216 s | 881 s | 67 / 0 | no |
| **TP2, registration fixed** | **884.9 s** | 216.2 s | 880.9 s | **67 / 0** | no |

Per-rank KV pool at TP2 is 29.94 GiB versus 12.27 GiB at TP1. The 6-trace
total is dominated by one fixed-length decode, so TP2 is within ~2% there;
the larger pool is the part that should matter under sustained load.

At the default `KVCACHED_NATIVE_IDLE_RECLAIM_UTILIZATION=0.75` the TP2 run
performed no idle retirement: with a 29.94 GiB per-rank pool and six traces no
rank's ledger reached the threshold. A forced-pressure check (single engine on
cards 6,7, threshold ≈ 0, three short requests) exercised the multi-rank RPC
path with no gate failures but retired 0 bytes, because completed requests
leave their blocks in the prefix cache and cached blocks remain owners until
evicted. Retirement therefore still depends on cold-prefix eviction happening,
which is the intended design. The check also hit the documented HCCL aicpu
exception (`0x2a`) when retrying the pair 4,5 while `npu-smi` showed foreign
processes holding those devices; 6,7 formed a communicator normally.

Host load matters: the reference runs were taken at load average ≈ 34 on the
192-core host, other runs at 100–200. Treat cross-run wall times as indicative
rather than a controlled A/B.

## Tensor parallel behavior

At TP1 with an in-process executor the scheduler drives retirement directly
in its own process; no RPC is involved. For multi-process ranks the scheduler
calls `kvcached_native_gate` once per idle point (and on a slow heartbeat
while any rank reports pressure); each rank retires its own unowned pages and
returns `pressure` / `reclaimed`. `KVCACHED_NATIVE_GATE=1` with
`world_size > 1` requires `NativeCapacityExecutor` and fails at startup
otherwise.

Hardware notes from the validation host:

- Only cards that exist as real devices in the container can form a
  communicator. On this host `/dev/davinci0-3` are not usable; TP2 works on
  4,7 and fails HCCL init (`RunAicpuCommInit`, `aicpu exception 0x2a`) on 0,1.
  Plain vLLM without kvcached fails the same way, so this is environment, not
  the gate.
- Two tensor-parallel engines cannot share the same card pair: the second
  engine's HCCL communicator fails to initialize. Give each engine its own
  pair.

## Prefix eviction order, budget headroom and weight residency (2026-11-24)

Two runs ran back to back on card 6 with identical configuration; only the
cached-prefix eviction order changed.

| Run | Total wall | Median | Max | ok / failed | Gate reclaims |
|---|---|---|---|---|---|
| FIFO order (default) | 2776.1 s | 274.9 s | 912.0 s | 497 / 5 | 31 |
| Value order (`VALUE_EVICT=1`) | 2787.8 s | 271.6 s | 913.2 s | 497 / 5 | 13 |

The value order evicts fewer blocks (13 versus 31 reclaims) but does not move
the wall time: on this workload the recompute saved by keeping recently used
prefixes is not measurable. It stays **off by default**; the estimator, the
floor knob and the handoff path remain available for workloads with long
reused prefixes.

Both runs used `KVCACHED_GPU_UTILIZATION=0.97`, and both were about 5 % faster
than the earlier 2926.3 s run taken at the `0.95` default. That change gives
the ledger roughly 1.8 GiB more usable memory before the driver headroom
starts. The earlier run used another card under a different host load, so treat
the comparison as indicative; the two new arms do show that `0.97` is stable.

### Cross-engine page handoff

Under a tight shared budget one engine can be rejected for the whole
`ENSURE_WAIT_S` window and die. The gate now writes a per-device handoff
request (`/dev/shm/kvcached-native-handoff-<digest>.json`, TTL 30 s) when an
`ensure` hits a capacity rejection. The peer scheduler evicts up to
`HANDOFF_EVICT` cold prefixes when it sees the request, and the peer worker
retires its unowned pages once at the next step boundary. The request is
ignored by its author and cleared when the requester succeeds. It fired in an
early run (27 peer releases), but it cannot help when the device has no
unowned pages at all — in that failure the headroom change was the actual fix.

### Weight residency (sleep mode)

For an idle peer, the handoff file alone does not wake `EngineCore`. Enable
the controller's idle-peer coordination with:

```bash
python tools/weight_residency_controller.py \
    --engine llm=http://127.0.0.1:8133 --engine vlm=http://127.0.0.1:8130 \
    --pressure-from llm --enable-peer-release \
    --device-key "$KVCACHED_NATIVE_DEVICE_KEY" \
    --handoff-dir "$KVCACHED_NATIVE_HANDOFF_DIR" --tick-s 1.0
```

The controller derives the same hashed handoff filename as worker gates;
`--peer-release-file PATH` overrides it. Derivation is opt-in and requires a
device key. Match `--peer-release-ttl-s` to `KVCACHED_NATIVE_HANDOFF_TTL_S`, and
set `KVCACHED_NATIVE_ROLE` to the corresponding controller engine name in every
rank. Use `--tick-s 1.0` or shorter: the one-second throttle does not override
the default five-second polling interval.

A fresh request nudges only an idle, awake peer with a one-token maintenance
request. New requests trigger TP peer-status checks immediately. Peer relief
tries at most four batches when pages remain shared, checking cumulative
physical reclamation on every rank. It stops on progress, no cold candidates,
or a cleared request. Evicted block counts alone do not prove space was freed;
a maintenance request still needs KV capacity. Busy peers follow the scheduler
path; sleeping peers require the normal wake protocol.

This coordination works without `--sleepable`: omit that option when testing
always-awake engines. Maintenance requests appear in service request and
latency metrics, so report their counts separately from replay requests.
The idle-peer path still requires full-pool NPU validation before it can be
considered verified for a deployment.

Whole-model sleep coexists with the native worker only after opting in with
`KVCACHED_NATIVE_ALLOW_SLEEP=1`: sleep level 1 freed 34.94 GiB in 1.26 s and
wake restored it in 0.73 s, with identical outputs and no device or gate
errors. A controller (`tools/weight_residency_controller.py`) wakes an engine
on an agent hint and releases it after a grace period when the pressure
engine's KV usage is high. It was validated end to end (sleep 1.58 s → hint →
wake 1.02 s → request 200 → idle → sleep 0.83 s); it is **not** part of the
measured 36-trace totals above.

Serving the sleeping engine needs `--enable-sleep-mode` on that engine as well
as `KVCACHED_NATIVE_ALLOW_SLEEP=1`. Without it, vllm-ascend appends
`expandable_segments:True` to `PYTORCH_NPU_ALLOC_CONF`, and `/sleep?level=1`
fails with `AssertionError: Expandable segments are not compatible with memory
pool` (HTTP 500). With the flag, the platform's `_disable_expandable_segments`
path runs and sleep/wake work under the native worker.

### Overcommit handoff: shrink before wake (2026-11-25)

Card 6, two engines of the same 27B model, LLM pool 32 GiB virtual / 471 375
tokens, VLM pool 1.9 GiB with sleep mode. With the VLM resident the shared
budget for both KV arenas is about 20.2 GB; with it asleep the LLM can map its
whole pool. The controller runs with `--pressure-from llm --sleepable vlm
--shrink-role llm --shrink-target-bytes 12 GiB`.

Pressure signal: `vllm:kv_cache_usage_perc` counts cached prefix blocks as
free, so a pool held by prefix cache reports ~0.03 while idle. The unambiguous
signal is `vllm:num_requests_waiting_by_reason{reason="capacity"}`; the
controller sleeps the sleepable engine when that is non-zero, and keeps the
last usage sample for the windows where vLLM exports none.

A truly idle vLLM blocks on its input queue, so a handoff file is read only
when the next step runs. The controller therefore nudges the pressure engine
with one token after writing the shrink request, and the scheduler also
answers shrink requests on busy steps (it runs between steps, so the
transition's fence only waits for the previous one). An answered generation is
not re-applied until the controller clears the file.

Measured run, in order:

| Stage | Observation |
|---|---|
| Wave 1, VLM resident | 12 × 16 876-token requests, 27.3 s; capacity waiting reaches 10 |
| Controller sleep | `sleep` 0.685 s at `capacity_waiting=10`, `kv_usage=0.034` |
| Wave 2, VLM asleep | 8 × 16 875-token requests, 18.16 s; LLM mapped 17.05 GB |
| Hint → shrink | 318 cold blocks evicted, 18.96 GB reclaimed, ACK mapped 9.19 GB (target 12 GB) |
| Wake | `/wake_up` 0.82 s, VLM chat 200 |

The failure this prevents was reproduced first: waking the VLM while the LLM
still held ~28 GB killed its EngineCore (`EngineDeadError`, device allocation
failure). The shrink ACK is therefore load-bearing, not advisory.

### Device OOM classification

Ascend status 207001 (`ACL_ERROR_RT_MEMORY_ALLOCATION`) is now normalised to
the `capacity_exhausted:` prefix after rollback, so a transient full device
takes the allocator-relief and elastic retry path instead of killing the
engine.

## Known issues

- **Do not enable `KVCACHED_NATIVE_RETIRE_ASYNC`.** An asynchronous unmap can
  race an in-flight kernel and fault the device with error `507011`
  (`device error type 3`). The default is `0`; retirement happens at idle
  points and in the synchronous pressure transition.
- A capacity rejection waits up to `KVCACHED_NATIVE_ENSURE_WAIT_S`; running the
  VLM under capacity admission instead produced repeated client timeouts
  (`vlm HTTP 0`), so both engines use the gate. When that window expires with
  no release from the peer or the controller, the EngineCore still dies: the
  capacity-waiting rule is what keeps the window from being reached.
- `task_159` returns five to six VLM HTTP 400s
  (`Number of samples, ... must be non-negative`); this predates the branch
  and is also present in the capacity baseline.
- The shared KV budget is derived from sampled free device memory. With two
  model copies resident, the budget is inherently tight; every switch above
  exists to keep a few hundred MiB of working headroom.
Dynamic admission and the over-water preemption guard account for the physical
pages retained by requests, native pins, and unfinished execution. Cold prefix
pages alone do not consume that active budget. When an active block shares a
large page with cached blocks, the whole page remains charged; TP uses the
largest rank-local charge. This can lower effective concurrency or trigger
recomputation before a sleeping peer wakes.


Automatic weight sleep uses `/sleep?level=1&mode=wait` so a request arriving
between the idle metric sample and the sleep call is drained, not aborted.
Hints wait for an in-flight sleep to finish before acknowledging an awake
engine. This requires the backend's multiprocess engine and sleep API to
support `mode=wait`; unsupported backends must report a sleep failure rather
than fall back to aborting requests. Hold and grace settings reduce sleep
frequency but do not replace this request-safety rule.

Automatic sleep is skipped when the engine's activity metrics fail or omit
the running-request sample. Adaptive hold changes apply to the current wake:
the hold deadline starts after wake completion using the updated duration,
so a slow shrink or restore does not consume that window. Requests that have
not yet reached the engine scheduler can still be absent from its metrics;
hold duration alone is not proof that such requests are protected.

Busy TP pressure probes also retire unowned pages in fenced batches at the
serialized scheduling boundary. `KVCACHED_NATIVE_MAINTENANCE_BYTES` defaults to
128 MiB per ordinary pass. When the shared physical budget has less than
`KVCACHED_NATIVE_GROWTH_HEADROOM_BYTES` (default 2 GiB) remaining on any rank,
maintenance performs at most four additional passes of at least 512 MiB each.
It retires garbage first and evicts cold prefixes only after a pass makes no
physical progress. Active requests and other owners of shared pages remain
protected. These bounded passes reduce late allocation stalls; they do not
provide an atomic capacity grant across engines. Async scheduling and
background unmapping remain unsupported by this path.

Set `KVCACHED_NATIVE_OWNERSHIP_DIFF=1` to enable incremental ownership delivery
in synchronous elastic mode (`KVCACHED_NATIVE_CAPACITY=0`). All scheduler and
worker processes must use the same code version. The first frame is a full
baseline; subsequent frames carry additions and releases with an exact base
epoch. Large changes may use a smaller full checkpoint instead. Missing,
repeated or out-of-order frames are rejected before execution.
Capacity admission and asynchronous scheduling are not supported by this mode.

Workers maintain logical-block and physical-page reference counts, preserving
shared pages until every owner releases them. Legacy full replacement and
execution-lifetime changes rebuild that cache when needed. Additional CPU
metadata scales with live block pairs and required physical pages; the mode
does not reserve additional NPU memory. The scheduler still scans authoritative
native managers and the block pool. The optimization reduces full-table
sorting, IPC payload and worker page projection; it does not eliminate that
scan. `KVCACHED_OWNERSHIP_DIFF` log samples report full and emitted pair counts,
not measured serialization bytes or performance gains.

With ownership diff enabled, `KVCACHED_NATIVE_OWNERSHIP_JOURNAL=1` also opts
into mutation-driven collection on the scheduler. Install it at startup,
before requests enter the native managers. Normal decode steps survey only
request lists and blocks whose metadata changed. Initial publication and a
successful prefix-cache reset still perform a full survey. Allocation,
prefix replacement and physical retirement policies are unchanged.

This requires synchronous scheduling, a shared native block pool with
`get_new_blocks`, `touch`, `free_blocks`, `unpin_blocks`, `_notify_reuse`,
`_insert_block_hash`, `_remove_cached_block_hashes` and `reset_prefix_cache`
mutation APIs. Independent pools, existing requests, replaced hooks/tables,
and changed block domains are rejected. Integrations must use these native
APIs for reference/hash/watcher changes and keep the observed request tables;
direct mutation outside those boundaries is unsupported. Additional CPU
metadata scales with pool ownership pairs and live per-request block
references; no additional HBM is reserved. The option is disabled by default.

For compatibility validation, `KVCACHED_NATIVE_OWNERSHIP_VERIFY=1` compares
each journal result with the existing full native survey before publishing
it. A mismatch fails before the sender advances its epoch or index. This
verification deliberately restores the scan cost and should be disabled
when measuring performance. Existing epoch and worker validation remain in
force in either mode. `KVCACHED_OWNERSHIP_DIFF` samples additionally report
full scans, checked requests and checked blocks for the journal path.

For TP admission with `KVCACHED_NATIVE_ADMIT_VALVE=1`, a closed valve with
waiting requests refreshes worker telemetry independently of the epoch-based
maintenance heartbeat. `KVCACHED_NATIVE_VALVE_POLL_S` sets the minimum interval
between these status probes (default 0.25 seconds). Successful periodic probes
are reused; failed attempts are also throttled. An open valve or empty waiting
queue adds no probe. Status probes do not initiate a completion fence or unmap.

Reopening requires complete successful telemetry from every expected rank;
the worst-rank physical occupancy and budget still apply. Missing, duplicate,
failed or invalid rank responses cannot relax the limit. Scheduler placement
estimates do not replace worker protection for pins, watchers or in-flight
execution. The reserve, margin and preemption thresholds are unchanged.

Set `KVCACHED_NATIVE_PAGE_LOCALITY=1` to opt into physical-page placement.
This requires the native gate, synchronous scheduling, one data-parallel
replica and `KVCACHED_NATIVE_CAPACITY=0`. The scheduler obtains validated
storage spans from every worker; ranks and cache groups must agree on each
block's physical-page projection. Unsupported layouts fail initialization.

Allocation consumes uncached free blocks before overwriting cached prefixes.
Within each class it prefers blocks that add fewer pages to the active set,
then uses the configured active zone and free-queue age to break ties. Cold
eviction prefers complete physical pages where the eviction bound permits;
ordinary bounded eviction remains the fallback. These are placement hints:
native hashes, reference counts, worker ownership and completion fences still
control data validity and physical retirement. Blocks are not migrated.

The page graph, reverse index and bounded lazy heap consume CPU memory
proportional to block-to-page edges and free blocks; they reserve no extra
HBM. This mode replaces the soft-zone queue wrapper, so block IDs need not
correspond to aligned groups of `KVCACHED_NATIVE_PAGE_BLOCKS` physical pages.
It can trade cache replacement order against page growth; throughput and hit
rate require workload-specific measurement. The option is disabled by default.

With locality enabled, `KVCACHED_NATIVE_PAGE_DENSITY=1` additionally prefers
fuller active pages when equally ranked blocks have the same cache status
and incremental physical cost. The preference activates only when projected
active physical bytes exceed 1.7 times the pool-normalized protected-block
size plus a two-block page-boundary allowance. It turns off below the same
allowance plus 1.4 times that size. These thresholds are placement heuristics,
not capacity grants or model-specific KV size estimates.

This lets free slots in dense pages win over slots in sparsely pinned pages
while retaining ordinary queue age when the pool is compact. It does not
move active blocks; sparse pages become reclaimable only as their owners
finish. Density scores are maintained through local page-neighbor updates,
adding CPU work on allocation and release while this mode is active. Status
reports distinguish scheduler placement counters from worker retirement
authority. `kvcached_native_ownership_summary` is a separate read-only worker
diagnostic; its per-kind byte counts can overlap and must not be summed.
Density selection is disabled by default and requires NPU workload validation.
