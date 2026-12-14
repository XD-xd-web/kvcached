# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic long-context multi-turn traces for replay.py.

This targets the memory regime where multi-turn active/warm KV working sets
exceed static awake KV limits (~26-28 GiB on dual 96 GiB cards) while fitting
inside kvcached's expanded ~48 GiB pool when a peer VLM engine sleeps.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random


TOKENS_PER_GIB_QWEN36_TP2 = 91282.0
DEFAULT_OUTPUT_MIN = 256
DEFAULT_OUTPUT_MAX = 768


def harvest_output_tokens(source_dir):
    """Collect empirical LLM output_tokens from recorded .trace.json files."""
    source = Path(source_dir)
    if not source.is_dir():
        raise ValueError(f'Source traces directory does not exist: {source}')
    outputs = []
    for path in sorted(source.glob('*.trace.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        for ev in data.get('events') or ():
            if ev.get('type') != 'llm':
                continue
            ot = int(ev.get('output_tokens') or 0)
            if ot > 0:
                outputs.append(ot)
    outputs.sort()
    return outputs


def harvest_vlm_events(source_dir):
    """Collect unique real (task, media, question, output_chars) VLM events."""
    source = Path(source_dir)
    if not source.is_dir():
        raise ValueError(f'Source traces directory does not exist: {source}')
    unique = {}
    for path in sorted(source.glob('*.trace.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        task = str(data.get('task') or '')
        for ev in data.get('events') or ():
            if ev.get('type') != 'vlm':
                continue
            media = ev.get('media')
            if not media:
                continue
            question = str(ev.get('question') or '')
            output_chars = int(ev.get('output_chars') or 800)
            key = (task, str(media), question)
            if key not in unique:
                unique[key] = dict(
                    task=task,
                    media=str(media),
                    question=question,
                    output_chars=output_chars,
                )
    return [unique[k] for k in sorted(unique)]


def _validate_args(args):
    if args.num_traces <= 0:
        raise ValueError('--num-traces must be positive')
    if args.turns <= 0:
        raise ValueError('--turns must be positive')
    if args.init_tokens_min <= 0 or args.init_tokens_min > args.init_tokens_max:
        raise ValueError('Invalid --init-tokens-min/max range')
    if args.delta_tokens_min < 0 or args.delta_tokens_min > args.delta_tokens_max:
        raise ValueError('Invalid --delta-tokens-min/max range')
    if args.tool_wait_min_ms < 0 or args.tool_wait_min_ms > args.tool_wait_max_ms:
        raise ValueError('Invalid --tool-wait-min/max range')
    if not 0.0 <= args.vlm_fraction <= 1.0:
        raise ValueError('--vlm-fraction must be between 0 and 1')
    if args.max_model_len <= 2048:
        raise ValueError('--max-model-len is too small')
    if args.recommended_concurrency <= 0:
        raise ValueError('--recommended-concurrency must be positive')
    safety_cap = args.max_model_len - 1024
    if args.init_tokens_max >= safety_cap:
        raise ValueError('Initial context tokens exceed safety cap')
    if args.output_tokens_min is not None or args.output_tokens_max is not None:
        out_min = (args.output_tokens_min
                   if args.output_tokens_min is not None else DEFAULT_OUTPUT_MIN)
        out_max = (args.output_tokens_max
                   if args.output_tokens_max is not None else max(out_min, DEFAULT_OUTPUT_MAX))
        if out_min <= 0 or out_min > out_max:
            raise ValueError('Invalid --output-tokens-min/max range')
        if args.init_tokens_max + out_max > safety_cap:
            raise ValueError('Initial context + output tokens exceed safety cap')
        return out_min, out_max
    return None, None


def generate_traces(args):
    explicit_min, explicit_max = _validate_args(args)
    out_dir = Path(args.out)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValueError(f'Output path is not a directory: {out_dir}')
        if any(out_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f'Refusing to overwrite non-empty output directory: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    vlm_pool = harvest_vlm_events(args.source_traces) if args.source_traces else []
    if args.require_vlm and not vlm_pool:
        raise ValueError('--require-vlm specified, but no VLM events were harvested')

    safety_cap = args.max_model_len - 1024
    max_out_cap = safety_cap - args.init_tokens_max
    if explicit_min is not None:
        output_pool = None
        out_min, out_max = explicit_min, explicit_max
        output_tokens_source = 'explicit_range'
    else:
        harvested = harvest_output_tokens(args.source_traces) if args.source_traces else []
        if harvested:
            output_pool = [min(v, max_out_cap) for v in harvested]
            out_min, out_max = min(output_pool), max(output_pool)
            output_tokens_source = 'harvested'
        else:
            output_pool = None
            out_min = min(DEFAULT_OUTPUT_MIN, max_out_cap)
            out_max = min(DEFAULT_OUTPUT_MAX, max_out_cap)
            output_tokens_source = 'default_realistic_range'

    vlm_count = 0
    if vlm_pool and args.vlm_fraction > 0:
        vlm_count = min(args.num_traces, max(1, round(args.num_traces * args.vlm_fraction)))
    vlm_indices = (
        {(k * args.num_traces) // vlm_count for k in range(vlm_count)}
        if vlm_count > 0 else set()
    )

    rng = random.Random(args.seed)
    manifest_entries = []
    total_llm_reqs = 0
    total_vlm_reqs = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_reuse_tokens = 0
    avg_ctx_sum = 0.0
    max_ctx_sum = 0
    vlm_cursor = 0

    for idx in range(args.num_traces):
        trace_id = f'longdoc-{idx:04d}'
        events = []
        turn_inputs = []
        turn_outputs = []
        cur_in = rng.randint(args.init_tokens_min, args.init_tokens_max)
        has_vlm = idx in vlm_indices
        vlm_turn = (
            rng.randint(max(1, args.turns // 3), max(1, (2 * args.turns) // 3))
            if has_vlm else -1
        )
        vlm_spec = None
        if has_vlm:
            vlm_spec = vlm_pool[vlm_cursor % len(vlm_pool)]
            vlm_cursor += 1
        task = vlm_spec['task'] if vlm_spec is not None else 'longdoc'

        for turn in range(1, args.turns + 1):
            out_tok = (
                rng.choice(output_pool)
                if output_pool is not None
                else rng.randint(out_min, out_max)
            )
            max_allowed_in = safety_cap - out_tok
            if turn == 1:
                cur_in = min(cur_in, max_allowed_in)
            else:
                delta = rng.randint(args.delta_tokens_min, args.delta_tokens_max)
                prev_in = turn_inputs[-1]
                cur_in = max(prev_in, min(prev_in + delta, max_allowed_in))
            assert cur_in + out_tok <= safety_cap
            events.append({
                'type': 'llm',
                't_ms': 0,
                'turn': turn,
                'step': 0,
                'input_tokens': cur_in,
                'output_tokens': out_tok,
            })
            turn_inputs.append(cur_in)
            turn_outputs.append(out_tok)

            if has_vlm and turn == vlm_turn and vlm_spec is not None:
                events.append({
                    'type': 'vlm',
                    't_ms': 0,
                    'media': vlm_spec['media'],
                    'question': vlm_spec['question'],
                    'output_chars': vlm_spec['output_chars'],
                })

            if turn < args.turns and args.tool_wait_max_ms > 0:
                wait_ms = rng.randint(args.tool_wait_min_ms, args.tool_wait_max_ms)
                if wait_ms > 0:
                    events.append({
                        'type': 'tool',
                        't_ms': 0,
                        'duration_ms': wait_ms,
                    })

        tr_in_sum = sum(turn_inputs)
        tr_out_sum = sum(turn_outputs)
        tr_max_in = max(turn_inputs)
        tr_reuse = tr_in_sum - tr_max_in
        tr_vlm = 1 if (has_vlm and vlm_spec is not None) else 0
        trace_obj = {
            'trace_id': trace_id,
            'task': task,
            'stats': {
                'llm_requests': args.turns,
                'vlm_requests': tr_vlm,
                'aux_requests': 0,
                'total_input_tokens': tr_in_sum,
                'total_output_tokens': tr_out_sum,
                'max_input_tokens': tr_max_in,
                'theoretical_prefix_hit_ratio': round(tr_reuse / max(1, tr_in_sum), 6),
            },
            'events': events,
        }
        filename = f'{trace_id}.trace.json'
        file_path = out_dir / filename
        payload = json.dumps(trace_obj, ensure_ascii=False, indent=2) + '\n'
        file_path.write_text(payload, encoding='utf-8', newline='\n')
        sha256 = hashlib.sha256(payload.encode('utf-8')).hexdigest()

        manifest_entries.append({
            'filename': filename,
            'trace_id': trace_id,
            'task': task,
            'sha256': sha256,
            'llm_requests': args.turns,
            'vlm_requests': tr_vlm,
            'total_input_tokens': tr_in_sum,
            'total_output_tokens': tr_out_sum,
        })
        total_llm_reqs += args.turns
        total_vlm_reqs += tr_vlm
        total_input_tokens += tr_in_sum
        total_output_tokens += tr_out_sum
        total_reuse_tokens += tr_reuse
        avg_ctx_sum += sum(turn_inputs) / len(turn_inputs)
        max_ctx_sum += tr_max_in

    avg_session_ctx = avg_ctx_sum / args.num_traces
    peak_session_ctx = max_ctx_sum / args.num_traces
    conc = min(args.recommended_concurrency, args.num_traces)
    est_avg_ws_gib = (conc * avg_session_ctx) / TOKENS_PER_GIB_QWEN36_TP2
    est_peak_ws_gib = (conc * peak_session_ctx) / TOKENS_PER_GIB_QWEN36_TP2

    manifest = {
        'generator': 'generate_longdoc_traces.py',
        'seed': args.seed,
        'config': {
            'num_traces': args.num_traces,
            'turns': args.turns,
            'init_tokens_min': args.init_tokens_min,
            'init_tokens_max': args.init_tokens_max,
            'delta_tokens_min': args.delta_tokens_min,
            'delta_tokens_max': args.delta_tokens_max,
            'output_tokens_min': out_min,
            'output_tokens_max': out_max,
            'output_tokens_source': output_tokens_source,
            'tool_wait_min_ms': args.tool_wait_min_ms,
            'tool_wait_max_ms': args.tool_wait_max_ms,
            'vlm_fraction': args.vlm_fraction,
            'max_model_len': args.max_model_len,
            'recommended_concurrency': args.recommended_concurrency,
        },
        'summary': {
            'traces': args.num_traces,
            'llm_requests': total_llm_reqs,
            'vlm_requests': total_vlm_reqs,
            'total_input_tokens': total_input_tokens,
            'total_output_tokens': total_output_tokens,
            'avg_output_tokens': round(total_output_tokens / max(1, total_llm_reqs), 1),
            'output_tokens_source': output_tokens_source,
            'avg_session_context_tokens': round(avg_session_ctx, 1),
            'avg_session_peak_context_tokens': round(peak_session_ctx, 1),
            'theoretical_prefix_hit_ratio': round(
                total_reuse_tokens / max(1, total_input_tokens), 6),
            'estimated_working_set_gib_at_c': round(est_avg_ws_gib, 2),
            'estimated_peak_working_set_gib_at_c': round(est_peak_ws_gib, 2),
        },
        'traces': manifest_entries,
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    (out_dir / 'trace-manifest.json').write_text(
        manifest_text, encoding='utf-8', newline='\n')
    return manifest


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description='Generate Phase-3 long-context multi-turn traces for replay.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--source-traces', default='')
    ap.add_argument('--require-vlm', action='store_true')
    ap.add_argument('--num-traces', type=int, default=144)
    ap.add_argument('--turns', type=int, default=8)
    ap.add_argument('--init-tokens-min', type=int, default=25000)
    ap.add_argument('--init-tokens-max', type=int, default=31000)
    ap.add_argument('--delta-tokens-min', type=int, default=1500)
    ap.add_argument('--delta-tokens-max', type=int, default=2100)
    ap.add_argument('--output-tokens-min', type=int, default=None)
    ap.add_argument('--output-tokens-max', type=int, default=None)
    ap.add_argument('--tool-wait-min-ms', type=int, default=7000)
    ap.add_argument('--tool-wait-max-ms', type=int, default=13000)
    ap.add_argument('--vlm-fraction', type=float, default=0.25)
    ap.add_argument('--max-model-len', type=int, default=49152)
    ap.add_argument('--recommended-concurrency', type=int, default=96)
    ap.add_argument('--seed', type=int, default=20261204)
    ap.add_argument('--overwrite', action='store_true')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    manifest = generate_traces(args)
    print(json.dumps(manifest['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
