#!/usr/bin/env python3
"""Download the recommended model into models/ (resumable).

Default: Qwen4-35B-A3B GSQ-RCO IQ3_XXS (~27 GB). ISTA-DASLab publishes only shard 1; shard 2 (the shared
11.5 GB table) is the unsloth UD-Q4_K_XL shard 2, linked under the GSQ name so llama.cpp finds both shards.

Usage:
    python outputs/download_model.py                       # GSQ-RCO IQ3_XXS (default, used by llm.py / llm.ps1)
    python outputs/download_model.py --variant ud-q4_k_xl  # previous default, ~36 GB
    python outputs/download_model.py --repo unsloth/Qwen4-35B-A3B-GGUF \
        --file UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
               UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
"""
import argparse
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNSLOTH = 'unsloth/Qwen4-35B-A3B-GGUF'
GSQ = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
UD_SHARD2 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'
# variant -> list of (repo, file in repo); plus optional (link name -> target name) inside models/
VARIANTS = {
    'gsq-iq3_xxs': ([(GSQ, 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'), (UNSLOTH, UD_SHARD2)],
                    {'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf': Path(UD_SHARD2).name}),
    'ud-q4_k_xl': ([(UNSLOTH, 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'), (UNSLOTH, UD_SHARD2)], {}),
}
DEFAULT_VARIANT = 'gsq-iq3_xxs'


def download(repo: str, name: str) -> None:
    dest = ROOT / 'models' / Path(name).name
    part = dest.with_name(dest.name + '.part')
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        print(f'Already present: {dest}')
        return
    url = f'https://huggingface.co/{repo}/resolve/main/{name}'
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={'User-Agent': 'local-llm-model-download'})
    if have:
        req.add_header('Range', f'bytes={have}-')
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:  # already complete
            part.replace(dest)
            print(f'Done: {dest}')
            return
        sys.exit(f'Download failed: HTTP {e.code} for {url}')
    if have and resp.status != 206:  # server ignored Range; start over
        have = 0
    total = int(resp.headers.get('Content-Length', 0)) + have
    print(f'Downloading {url}\n -> {dest} ({total / 1e9:.1f} GB)')
    done = have
    with resp, open(part, 'ab' if have else 'wb') as f:
        while chunk := resp.read(8 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f'\r{done / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * done / total:5.1f}%)', end='', flush=True)
    print()
    part.replace(dest)
    print(f'Done: {dest}')


def link_shard(link: Path, target: Path) -> None:
    """Expose `target` under a second name: hard link, else symlink, else copy."""
    if link.exists() or link.is_symlink():
        print(f'Already present: {link}')
        return
    try:
        os.link(target, link)
    except OSError:
        try:
            link.symlink_to(target.name)
        except OSError:
            print(f'Copying {target.name} -> {link.name} (links not permitted here)')
            shutil.copyfile(target, link)
    print(f'Linked: {link.name} -> {target.name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variant', choices=sorted(VARIANTS), default=DEFAULT_VARIANT)
    ap.add_argument('--repo', help='custom Hugging Face repo (use with --file)')
    ap.add_argument('--file', nargs='+', help='one or more files in --repo; sharded models list every shard')
    args = ap.parse_args()

    if args.repo or args.file:
        if not (args.repo and args.file):
            sys.exit('--repo and --file go together.')
        for name in args.file:
            download(args.repo, name)
        return
    files, links = VARIANTS[args.variant]
    for repo, name in files:
        download(repo, name)
    models = ROOT / 'models'
    for link, target in links.items():
        link_shard(models / link, models / target)


if __name__ == '__main__':
    main()
