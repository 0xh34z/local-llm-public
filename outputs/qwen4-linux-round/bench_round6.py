#!/usr/bin/env python3
"""Round 6 bracketed A/B: DeltaNet state written straight into the recurrent cache (GDN+CPY fusion),
packed-rows scan for multi-token batches, and 128-token chunked scan for long ubatches.

Cases: ctrl (Round 5 backend), cand (Round 6 backend).
Usage: python3 outputs/qwen4-linux-round/bench_round6.py [--rounds 2] [--cand <backend dir name>]
Writes outputs/qwen4-linux-round/round6-vk-gdn-cache-chunked.json
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bench_optimal  # noqa: E402  (installs BACKENDS/<tag> resolver)
import bench_qwen4 as bench  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--ctrl', default='llama-e73bdeb-vk-qwen4-round5')
    ap.add_argument('--cand', default='llama-e73bdeb-vk-qwen4-round6')
    ap.add_argument('--vocab', type=Path, default=bench_optimal.DEFAULT_VOCAB)
    ap.add_argument('--skip-bench', action='store_true')
    args = ap.parse_args()

    cases = [('ctrl', args.ctrl), ('cand', args.cand)]
    bench_rows = []
    if not args.skip_bench:
        bargs = ['-ub', '1024', '-p', '4,512,1024,2048', '-n', '32', '-r', '3', '-d', '0,8192']
        for r in range(args.rounds):
            order = cases if r % 2 == 0 else list(reversed(cases))
            for label, tag in order:
                res = bench.run_llama_bench(f'r6-{label}-{r + 1}', 'vulkan', tag, bargs)
                res.update({'case': label, 'round': r + 1})
                bench_rows.append(res)

    sargs = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
             '--spec-draft-vocab', str(args.vocab)]
    runs = []
    for r in range(args.rounds):
        order = cases if r % 2 == 0 else list(reversed(cases))
        for label, tag in order:
            res = bench.run_server_case(f'r6-{label}-{r + 1}', 'vulkan', tag, sargs, bench_optimal.requests(), port=9945)
            res.update({'case': label, 'round': r + 1})
            runs.append(res)

    bench.save_json('round6-vk-gdn-cache-chunked.json', {
        'model': str(bench.MODEL.name),
        'control_backend': args.ctrl,
        'candidate_backend': args.cand,
        'server_args': sargs,
        'llama_bench': bench_rows,
        'llama_server': runs,
    })


if __name__ == '__main__':
    main()
