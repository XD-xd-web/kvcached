# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Phase-3 long-doc multi-turn trace generator."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).parents[1]


def load_generator():
    spec = importlib.util.spec_from_file_location(
        'generate_longdoc_traces', ROOT / 'tools/generate_longdoc_traces.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['generate_longdoc_traces'] = mod
    spec.loader.exec_module(mod)
    return mod


gen = load_generator()


class GenerateLongDocTracesTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix='kvcached-longdoc-'))
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def _make_source_traces(self):
        src = self.tmpdir / 'src_traces'
        src.mkdir()
        samples = [
            ('t1', 'task_a', 'clip1.mp4', 'Describe clip 1', 640, [311, 527]),
            ('t2', 'task_b', 'frame2.jpg', 'Describe image 2', 320, [419, 688]),
        ]
        for tid, task, media, question, chars, outs in samples:
            (src / f'{tid}.trace.json').write_text(json.dumps({
                'trace_id': tid,
                'task': task,
                'stats': {'llm_requests': len(outs), 'vlm_requests': 1},
                'events': [
                    *[{'type': 'llm', 't_ms': 0, 'input_tokens': 1000 + i * 200,
                       'output_tokens': ot} for i, ot in enumerate(outs)],
                    {'type': 'vlm', 't_ms': 100, 'media': f'/tmp/{media}',
                     'question': question, 'output_chars': chars},
                ],
            }), encoding='utf-8')
        return src

    def test_schema_compatibility_monotonic_tokens_and_safety_cap(self):
        out = self.tmpdir / 'out_schema'
        src = self._make_source_traces()
        manifest = gen.generate_traces(gen.parse_args([
            '--out', str(out),
            '--source-traces', str(src),
            '--require-vlm',
            '--num-traces', '12',
            '--turns', '8',
            '--vlm-fraction', '0.25',
            '--max-model-len', '49152',
        ]))
        self.assertEqual(manifest['summary']['traces'], 12)
        self.assertEqual(manifest['summary']['llm_requests'], 96)
        self.assertEqual(manifest['summary']['vlm_requests'], 3)
        self.assertEqual(manifest['summary']['output_tokens_source'], 'harvested')

        trace_files = sorted(out.glob('*.trace.json'))
        self.assertEqual(len(trace_files), 12)
        vlm_pairs = set()
        for path in trace_files:
            tr = json.loads(path.read_text(encoding='utf-8'))
            self.assertIn('trace_id', tr)
            self.assertIn('task', tr)
            self.assertGreater(tr['stats']['llm_requests'], 0)
            prev_in = 0
            llm_count = 0
            for ev in tr['events']:
                if ev['type'] == 'llm':
                    llm_count += 1
                    self.assertIn(ev['output_tokens'], {311, 419, 527, 688})
                    self.assertGreaterEqual(ev['input_tokens'], prev_in)
                    self.assertLessEqual(
                        ev['input_tokens'] + ev['output_tokens'], 49152 - 1024)
                    prev_in = ev['input_tokens']
                elif ev['type'] == 'vlm':
                    vlm_pairs.add((tr['task'], ev['media'], ev['question']))
                    self.assertGreater(ev['output_chars'], 0)
                elif ev['type'] == 'tool':
                    self.assertGreaterEqual(ev['duration_ms'], 0)
                else:
                    self.fail(f'Unexpected event type: {ev["type"]}')
            self.assertEqual(llm_count, 8)
        self.assertEqual(vlm_pairs, {
            ('task_a', '/tmp/clip1.mp4', 'Describe clip 1'),
            ('task_b', '/tmp/frame2.jpg', 'Describe image 2'),
        })

    def test_deterministic_output_hashes_for_same_seed(self):
        out_a = self.tmpdir / 'run_a'
        out_b = self.tmpdir / 'run_b'
        src = self._make_source_traces()
        man_a = gen.generate_traces(gen.parse_args([
            '--out', str(out_a), '--source-traces', str(src),
            '--num-traces', '10', '--seed', '12345',
        ]))
        man_b = gen.generate_traces(gen.parse_args([
            '--out', str(out_b), '--source-traces', str(src),
            '--num-traces', '10', '--seed', '12345',
        ]))
        self.assertEqual(man_a['traces'], man_b['traces'])

    def test_refuses_overwrite_non_empty_dir_unless_explicit(self):
        out = self.tmpdir / 'existing'
        out.mkdir()
        (out / 'keep.txt').write_text('do not touch', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            gen.generate_traces(gen.parse_args([
                '--out', str(out), '--num-traces', '4',
            ]))
        gen.generate_traces(gen.parse_args([
            '--out', str(out), '--num-traces', '4', '--overwrite',
        ]))
        self.assertTrue((out / 'trace-manifest.json').exists())

    def test_default_working_set_exceeds_stock_max_and_fits_kvcached(self):
        out = self.tmpdir / 'default_ws'
        manifest = gen.generate_traces(gen.parse_args([
            '--out', str(out),
        ]))
        summary = manifest['summary']
        self.assertEqual(summary['traces'], 144)
        self.assertEqual(summary['llm_requests'], 144 * 8)
        self.assertEqual(summary['output_tokens_source'], 'default_realistic_range')
        self.assertGreater(summary['estimated_working_set_gib_at_c'], 30.0)
        self.assertLess(summary['estimated_working_set_gib_at_c'], 46.0)
        self.assertGreaterEqual(summary['theoretical_prefix_hit_ratio'], 0.80)
        for path in sorted(out.glob('*.trace.json'))[:10]:
            tr = json.loads(path.read_text(encoding='utf-8'))
            for ev in tr['events']:
                if ev['type'] == 'llm':
                    self.assertTrue(256 <= ev['output_tokens'] <= 768)
                    self.assertLessEqual(ev['input_tokens'] + ev['output_tokens'], 49152 - 1024)


if __name__ == '__main__':
    unittest.main()
