#!/usr/bin/env python3
"""Download the recommended model into models/ (resumable, size-verified).

Default: Qwen4-35B-A3B GSQ-RCO IQ3_XXS (~27 GB). ISTA-DASLab publishes only shard 1; shard 2 (the shared
11.5 GB table) is the unsloth UD-Q4_K_XL shard 2, linked under the GSQ name so llama.cpp finds both shards.

Usage:
    python outputs/download_model.py                       # GSQ-RCO IQ3_XXS (default, used by llm.py / llm.ps1)
    python outputs/download_model.py --variant ud-q4_k_xl  # previous default, ~36 GB
    python outputs/download_model.py --repo unsloth/Qwen4-35B-A3B-GGUF \
        --file UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
               UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf

Set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) in the environment for gated repositories.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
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
_SHA256_RE = re.compile(r'^[0-9a-fA-F]{64}$')
_CONTENT_RANGE_TOTAL_RE = re.compile(r'bytes\s+\d+-\d+/(\d+)')


def _auth_headers() -> dict[str, str]:
    headers = {'User-Agent': 'local-llm-model-download'}
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token.strip()}'
    return headers


def _parse_sha256_header(headers) -> str | None:
    """Extract the LFS SHA-256 from X-Linked-Etag (never ETag, which on HF Xet CDN is the Xet hash)."""
    raw = headers.get('X-Linked-Etag')
    if not raw:
        return None
    cleaned = raw.strip().strip('"').removeprefix('W/"').strip('"')
    if _SHA256_RE.fullmatch(cleaned):
        return cleaned.lower()
    return None


class _LinkedMetadataRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture X-Linked-Size / X-Linked-Etag from HF 3xx hops before redirecting to the CDN."""

    def __init__(self) -> None:
        self.linked_size = 0
        self.linked_sha: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self.linked_size:
            raw_size = headers.get('X-Linked-Size')
            if raw_size:
                try:
                    self.linked_size = int(raw_size)
                except ValueError:
                    pass
        if self.linked_sha is None:
            self.linked_sha = _parse_sha256_header(headers)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _probe_remote(url: str) -> tuple[int, str | None]:
    """Return (remote_size, sha256_or_none) via a HEAD request, preserving 3xx X-Linked-* headers."""
    handler = _LinkedMetadataRedirectHandler()
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers=_auth_headers(), method='HEAD')
    try:
        with opener.open(req, timeout=30) as resp:
            size = handler.linked_size or int(resp.headers.get('X-Linked-Size') or resp.headers.get('Content-Length') or 0)
            sha = handler.linked_sha or _parse_sha256_header(resp.headers)
            return size, sha
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return handler.linked_size, handler.linked_sha


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def download(repo: str, name: str, verify_sha256: bool = False) -> None:
    dest = ROOT / 'models' / Path(name).name
    part = dest.with_name(dest.name + '.part')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        print(f'Already present: {dest}')
        return
    if dest.is_symlink() and not dest.exists():
        dest.unlink()

    url = f'https://huggingface.co/{repo}/resolve/main/{name}'
    remote_size, expected_sha = _probe_remote(url)
    have = part.stat().st_size if part.is_file() else 0
    if have and remote_size and have > remote_size:
        print(f'Existing partial file {part.name} ({have} B) exceeds remote size ({remote_size} B); restarting.')
        part.unlink()
        have = 0

    req = urllib.request.Request(url, headers=_auth_headers())
    if have:
        req.add_header('Range', f'bytes={have}-')
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        code = e.code
        e.close()
        if code == 416 and have:
            if remote_size and have == remote_size:
                if verify_sha256 and expected_sha:
                    actual = _file_sha256(part)
                    if actual != expected_sha:
                        part.unlink()
                        sys.exit(f'SHA-256 mismatch on {part.name}; deleted partial file. Re-run to download again.')
                part.replace(dest)
                print(f'Done (verified complete): {dest}')
                return
            sys.exit(
                f'HTTP 416 for {url} (local partial size {have} B, remote {remote_size or "unknown"} B).\n'
                f'Remove {part} and re-run to start fresh.'
            )
        hint = ' (set HF_TOKEN for gated repos)' if code in (401, 403) else ''
        sys.exit(f'Download failed: HTTP {code} for {url}{hint}')
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        sys.exit(f'Download failed ({e}). Partial file kept at {part}; re-run to resume.')

    if have and resp.status != 206:  # server ignored Range; start over
        have = 0

    total = remote_size
    if resp.status == 206:
        cr = resp.headers.get('Content-Range', '')
        if m := _CONTENT_RANGE_TOTAL_RE.search(cr):
            total = int(m.group(1))
    if not total:
        cl = int(resp.headers.get('Content-Length') or 0)
        total = (cl + have) if cl else 0
    expected_sha = expected_sha or _parse_sha256_header(resp.headers)

    print(f'Downloading {url}\n -> {dest} ({total / 1e9:.1f} GB)' if total else f'Downloading {url}\n -> {dest}')
    done = have
    sha = hashlib.sha256() if (have == 0 and expected_sha) else None
    try:
        with resp, open(part, 'ab' if have else 'wb') as f:
            while chunk := resp.read(8 << 20):
                f.write(chunk)
                if sha is not None:
                    sha.update(chunk)
                done += len(chunk)
                if total:
                    print(f'\r{done / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * done / total:5.1f}%)', end='', flush=True)
    except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, OSError) as e:
        print()
        sys.exit(f'Download interrupted at {done / 1e9:.2f} GB ({e}). Re-run to resume.')
    print()

    if total and done != total:
        sys.exit(
            f'Incomplete download: received {done} of {total} bytes. '
            f'Partial file kept at {part}; re-run to resume.'
        )
    if not total and done == 0:
        part.unlink(missing_ok=True)
        sys.exit(f'Empty response from {url}.')

    if sha is not None and expected_sha:
        actual = sha.hexdigest().lower()
        if actual != expected_sha:
            part.unlink(missing_ok=True)
            sys.exit(f'SHA-256 mismatch for {dest.name} (expected {expected_sha}, got {actual}); deleted corrupt download.')
    elif verify_sha256 and expected_sha:
        print(f'Verifying SHA-256 of resumed file {part.name} ...')
        actual = _file_sha256(part)
        if actual != expected_sha:
            part.unlink(missing_ok=True)
            sys.exit(f'SHA-256 mismatch for {dest.name} (expected {expected_sha}, got {actual}); deleted corrupt download.')

    part.replace(dest)
    print(f'Done: {dest}')


def link_shard(link: Path, target: Path) -> None:
    """Expose `target` under a second name: hard link, else symlink, else copy."""
    if link.is_file():
        print(f'Already present: {link}')
        return
    if link.is_symlink():
        # Broken symlink (is_file() was False); remove and recreate
        link.unlink()
    if not target.is_file():
        sys.exit(f'Cannot link {link.name}: target shard missing ({target}).')
    try:
        os.link(target, link)
    except OSError:
        try:
            link.symlink_to(target.name)
        except OSError:
            print(f'Copying {target.name} -> {link.name} (links not permitted here)')
            shutil.copyfile(target, link)
    print(f'Linked: {link.name} -> {target.name}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variant', choices=sorted(VARIANTS), default=DEFAULT_VARIANT)
    ap.add_argument('--repo', help='custom Hugging Face repo (use with --file)')
    ap.add_argument('--file', nargs='+', help='one or more files in --repo; sharded models list every shard')
    ap.add_argument('--verify', action='store_true', help='verify full-file SHA-256 even on resumed downloads')
    args = ap.parse_args()

    if args.repo or args.file:
        if not (args.repo and args.file):
            sys.exit('--repo and --file go together.')
        for name in args.file:
            download(args.repo, name, verify_sha256=args.verify)
        return
    files, links = VARIANTS[args.variant]
    for repo, name in files:
        download(repo, name, verify_sha256=args.verify)
    models = ROOT / 'models'
    for link, target in links.items():
        link_shard(models / link, models / target)


if __name__ == '__main__':
    main()
