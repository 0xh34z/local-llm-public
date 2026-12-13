#!/usr/bin/env python3
"""A/B: adaptive MTP draft length (server patch) vs fixed n_max 3. Writes adaptive-draft.json."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bench_dutch as bd  # noqa: E402

bench = bd.bench
OPT, ADA = 'llama-c01ae7b-vk-qwen4-optimal', 'llama-e73bdeb-vk-qwen4-adaptive'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--opt', default=OPT)
    ap.add_argument('--ada', default=ADA)
    args = ap.parse_args()

    base = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '1024', '--spec-type', 'draft-mtp'] + bd.VOCAB
    cases = [
        ('fixed-n3', args.opt, base + ['--spec-draft-n-max', '3']),
        ('adapt-n3', args.ada, base + ['--spec-draft-n-max', '3']),
        ('adapt-n4', args.ada, base + ['--spec-draft-n-max', '4']),
    ]
    runs = []
    for r in range(2):
        for label, tag, extra in (cases if r == 0 else cases[::-1]):
            res = bench.run_server_case(f'ada-{label}-r{r + 1}', 'vulkan', tag, extra, bd.requests(), port=9947)
            res['case'], res['round'] = label, r + 1
            runs.append(res)
    bench.save_json('adaptive-draft.json', {'model': str(bench.MODEL.name), 'cases': [c[0] for c in cases], 'runs': runs})


if __name__ == '__main__':
    main()
