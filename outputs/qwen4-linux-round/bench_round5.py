#!/usr/bin/env python3
"""Round 5 bracketed A/B: weighted MoE multi-add + strided sigmoid-mul fusion + grouped MUL_MAT_ID MMVQ.

Cases: ctrl (Round 4 backend), cand (Round 5 backend), cand-nogrp (Round 5 with GGML_VK_NO_GROUPED_MMID=1).
Usage: python3 outputs/qwen4-linux-round/bench_round5.py [--rounds 2] [--skip-bench]
Writes outputs/qwen4-linux-round/round5-vk-fusion-grouped-mmid.json
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bench_optimal  # noqa: E402  (installs BACKENDS/<tag> resolver)
import bench_qwen4 as bench  # noqa: E402

ENV_TOGGLE = 'GGML_VK_NO_GROUPED_MMID'


def with_env(flag: bool, fn, *a, **kw):
    if flag:
        os.environ[ENV_TOGGLE] = '1'
    else:
        os.environ.pop(ENV_TOGGLE, None)
    try:
        return fn(*a, **kw)
    finally:
        os.environ.pop(ENV_TOGGLE, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--ctrl', default='llama-e73bdeb-vk-qwen4-round4')
    ap.add_argument('--cand', default='llama-e73bdeb-vk-qwen4-round5')
    ap.add_argument('--vocab', type=Path, default=bench_optimal.DEFAULT_VOCAB)
    ap.add_argument('--skip-bench', action='store_true')
    args = ap.parse_args()

    cases = [('ctrl', args.ctrl, False), ('cand', args.cand, False), ('cand-nogrp', args.cand, True)]
    bench_rows = []
    if not args.skip_bench:
        bargs = ['-ub', '1024', '-p', '4,512,1024', '-n', '32', '-r', '3', '-d', '0,8192']
        for r in range(args.rounds):
            order = cases if r % 2 == 0 else list(reversed(cases))
            for label, tag, off in order:
                res = with_env(off, bench.run_llama_bench, f'r5-{label}-{r + 1}', 'vulkan', tag, bargs)
                res.update({'case': label, 'round': r + 1})
                bench_rows.append(res)

    sargs = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
             '--spec-draft-vocab', str(args.vocab)]
    runs = []
    for r in range(args.rounds):
        order = cases if r % 2 == 0 else list(reversed(cases))
        for label, tag, off in order:
            res = with_env(off, bench.run_server_case, f'r5-{label}-{r + 1}', 'vulkan', tag, sargs,
                           bench_optimal.requests(), port=9945)
            res.update({'case': label, 'round': r + 1})
            runs.append(res)

    bench.save_json('round5-vk-fusion-grouped-mmid.json', {
        'model': str(bench.MODEL.name),
        'control_backend': args.ctrl,
        'candidate_backend': args.cand,
        'cases': [{'label': c[0], 'backend_dir': c[1], 'env': {ENV_TOGGLE: '1'} if c[2] else {}} for c in cases],
        'server_args': sargs,
        'llama_bench': bench_rows,
        'llama_server': runs,
    })


if __name__ == '__main__':
    main()
