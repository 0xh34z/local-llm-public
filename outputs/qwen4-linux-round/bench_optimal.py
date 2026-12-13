#!/usr/bin/env python3
"""Bracketed A/B for the optimal Vulkan build (IQ row-group shaders + #34454/#34202/#31031) and trimmed draft vocab.

Usage: python3 outputs/qwen4-linux-round/bench_optimal.py [--rounds 2]
Writes outputs/qwen4-linux-round/optimal-build.json
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bench_qwen4 as bench  # noqa: E402

ROOT = bench.ROOT
BACKENDS = ROOT / 'work' / 'backends'
DEFAULT_VOCAB = ROOT / 'vocab' / 'qwen4-en-code-nl48.json'
WORK_VOCAB_DIR = ROOT / 'work' / 'qwen4-linux-round' / 'draft-vocab'


def _backend_dir(backend: str, tag: str | None = None) -> Path:
    if not tag:
        return bench.llm.resolve_server(None, backend).parent
    return BACKENDS / tag


bench.backend_dir = _backend_dir


def requests() -> list[dict]:
    reqs = bench.build_standard_requests()
    reqs.append({
        'name': 'dutch_explain',
        'payload': {
            'model': 'local',
            'messages': [{'role': 'user', 'content': (
                'Leg in het Nederlands uit hoe speculatieve decodering met een MTP-laag werkt bij een '
                'Mixture-of-Experts taalmodel op een laptop met gedeeld geheugen, en waarom geheugenbandbreedte '
                'de snelheid bepaalt. Gebruik korte alinea\'s.')}],
            'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 42, 'max_tokens': 320,
            'chat_template_kwargs': {'enable_thinking': False},
        },
    })
    return reqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--v1', default='llama-e73bdeb-vk-qwen4-patched')
    ap.add_argument('--opt', default='llama-e73bdeb-vk-qwen4-adaptive')
    ap.add_argument('--vocab', type=Path, default=DEFAULT_VOCAB)
    args = ap.parse_args()
    base = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']
    cases = [
        ('v1', args.v1, base),
        ('opt', args.opt, base),
        ('opt+nl48', args.opt, base + ['--spec-draft-vocab', str(args.vocab)]),
    ]
    code32 = WORK_VOCAB_DIR / 'upstream' / 'code32.json'
    if code32.is_file():
        cases.append(('opt+code32', args.opt, base + ['--spec-draft-vocab', str(code32)]))
    runs = []
    for r in range(args.rounds):
        order = cases if r % 2 == 0 else list(reversed(cases))
        for label, tag, extra in order:
            res = bench.run_server_case(f'{label}-r{r + 1}', 'vulkan', tag, extra, requests(), port=9945)
            res['case'] = label
            res['round'] = r + 1
            runs.append(res)
    bench.save_json('optimal-build.json', {
        'model': str(bench.MODEL.name),
        'cases': [{'label': c[0], 'backend_dir': c[1], 'args': c[2]} for c in cases],
        'runs': runs,
    })


if __name__ == '__main__':
    main()
