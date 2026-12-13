"""Validate that every JSON file in outputs/ and vocab/ is strict UTF-8 JSON."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {'node_modules', 'work', '.git', '__pycache__'}


def main() -> int:
    failures = []
    count = 0
    for base in (ROOT / 'outputs', ROOT / 'vocab'):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*.json')):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            count += 1
            try:
                json.loads(path.read_text(encoding='utf-8'))
            except Exception as exc:
                failures.append(f'{path.relative_to(ROOT)}: {exc}')
    if failures:
        print(f'Found {len(failures)} invalid JSON file(s):')
        for failure in failures:
            print(f'  {failure}')
        return 1
    print(f'JSON OK ({count} files)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
