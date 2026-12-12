#!/usr/bin/env python3
"""Dutch decode sweep: MTP draft length / p-min / spec off, with code regression check.

Usage: python3 outputs/qwen4-linux-round/bench_dutch.py
Writes outputs/qwen4-linux-round/dutch-sweep.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_optimal as bo  # noqa: E402  (patches backend dir + runtime env)

bench = bo.bench
TAG = 'llama-c01ae7b-vk-qwen4-optimal'
VOCAB = ['--spec-draft-vocab', str(bo.VOCAB_DIR / 'en-code-nl48.json')]
NL_PROMPTS = [
    'Leg in het Nederlands uit hoe speculatieve decodering met een MTP-laag werkt bij een Mixture-of-Experts '
    'taalmodel op een laptop met gedeeld geheugen, en waarom geheugenbandbreedte de snelheid bepaalt. Gebruik korte alinea\'s.',
    'Schrijf een zakelijke e-mail in het Nederlands aan een klant waarin je uitlegt dat de levering van hun bestelling '
    'twee weken vertraagd is, met excuses en een voorstel voor compensatie.',
]


def requests() -> list[dict]:
    reqs = [r for r in bench.build_standard_requests() if r['name'] in ('warmup', 'code_novel', 'code_edit_reuse')]
    for i, p in enumerate(NL_PROMPTS):
        for temp in (0.6, 0.0):
            reqs.append({'name': f'nl{i + 1}_t{temp}', 'payload': {
                'model': 'local', 'messages': [{'role': 'user', 'content': p}],
                'temperature': temp, 'top_p': 0.95, 'top_k': 20, 'seed': 42, 'max_tokens': 320,
                'chat_template_kwargs': {'enable_thinking': False}}})
    return reqs


def main() -> None:
    base = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '1024']
    mtp = lambda n, p=0.0: base + ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(n)] + (
        ['--spec-draft-p-min', str(p)] if p else []) + VOCAB
    cases = [
        ('off', base),
        ('n3', mtp(3)),
        ('n3-p0.5', mtp(3, 0.5)),
        ('n3-p0.7', mtp(3, 0.7)),
        ('n3-p0.85', mtp(3, 0.85)),
        ('n2', mtp(2)),
        ('n1', mtp(1)),
        ('n4-p0.7', mtp(4, 0.7)),
    ]
    runs = []
    for label, extra in cases:
        res = bench.run_server_case(f'nl-{label}', 'vulkan', TAG, extra, requests(), port=9946)
        res['case'] = label
        runs.append(res)
    bench.save_json('dutch-sweep.json', {'model': str(bench.MODEL.name), 'backend': TAG,
                                         'cases': [{'label': c[0], 'args': c[1]} for c in cases], 'runs': runs})


if __name__ == '__main__':
    main()
