#!/usr/bin/env python3
"""Install an official llama.cpp release (ROCm or Vulkan, Windows or Linux) into work/backends and activate it.

Usage:
    python outputs/update_backend.py                          # newest release for platform default backend
    python outputs/update_backend.py --backend vulkan         # install Vulkan release
    python outputs/update_backend.py --tag b13171             # specific release
    python outputs/update_backend.py --model models/x.gguf    # smoke-test before switching

The active backend is recorded in work/backends/current.txt (ROCm) or
work/backends/current-vulkan.txt (Vulkan) as a path relative to work/backends.
Old versions stay on disk for rollback. Set GITHUB_TOKEN to avoid GitHub API rate limits.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outputs.llm_common import (  # noqa: E402
    BACKENDS_DIR as BACKENDS,
    DEFAULT_BACKEND,
    IS_WIN,
    SERVER_BIN,
    build_runtime_env,
    current_backend_file as current_file,
    has_embedded_mtp,
    read_rocm_requirements,
    rocm_runtime_ready,
)

API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases'
PATTERNS = {
    'rocm': (
        ['llama-*-bin-win-rocm-*-x64.zip']
        if IS_WIN
        else ['llama-*-bin-ubuntu-rocm-*-x64.tar.gz', 'llama-*-bin-ubuntu-rocm-*-x64.zip']
    ),
    'vulkan': (
        ['llama-*-bin-win-vulkan-x64.zip']
        if IS_WIN
        else ['llama-*-bin-ubuntu-vulkan-x64.tar.gz', 'llama-*-bin-ubuntu-vulkan-x64.zip']
    ),
}
ROCM_INDEX_URL = 'https://stable.repo.amd.com/rocm/whl-next/'


def _github_headers(accept_json: bool = True) -> dict[str, str]:
    headers = {'User-Agent': 'local-llm-updater'}
    if accept_json:
        headers['Accept'] = 'application/vnd.github+json'
    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token.strip()}'
    return headers


def get_json(url: str):
    req = urllib.request.Request(url, headers=_github_headers(accept_json=True))
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        hint = ' (rate-limited; set GITHUB_TOKEN)' if e.code == 403 else ''
        sys.exit(f'GitHub API request failed: HTTP {e.code} for {url}{hint}')
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        sys.exit(f'GitHub API request failed for {url}: {e}')


def backend_assets(release: dict, backend: str) -> list[dict]:
    pats = PATTERNS[backend]
    return [
        a for a in release.get('assets', [])
        if any(fnmatch.fnmatch(a['name'], pat) for pat in pats)
    ]


def find_release(tag: str | None, backend: str) -> dict:
    if tag:
        releases = [get_json(f'{API}/tags/{tag}')]
    else:
        # /releases/latest can point at a non-build placeholder, and upstream flags every
        # build as a pre-release, so take the newest non-draft release that ships the asset.
        releases = [r for r in get_json(f'{API}?per_page=50') if not r.get('draft')]
    for release in releases:
        if backend_assets(release, backend):
            return release
    sys.exit(
        f'No release with a {backend} asset ({", ".join(PATTERNS[backend])}) found'
        + (f' for tag {tag}.' if tag else '.')
    )


def download(asset: dict, dest_archive: Path) -> None:
    print(f"Downloading {asset['browser_download_url']}")
    req = urllib.request.Request(asset['browser_download_url'], headers=_github_headers(accept_json=False))
    sha = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(dest_archive, 'wb') as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                sha.update(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        dest_archive.unlink(missing_ok=True)
        sys.exit(f"Download failed for {asset['name']}: {e}")
    digest = asset.get('digest') or ''
    if digest.startswith('sha256:'):
        if sha.hexdigest().lower() != digest[7:].lower():
            dest_archive.unlink(missing_ok=True)
            sys.exit(f"SHA256 mismatch for {asset['name']}")
    else:
        print(f"Note: GitHub release asset {asset['name']} has no sha256 digest metadata; skipped digest check.")


def ensure_runtime(gfx: str) -> None:
    """Create the isolated ROCm runtime venv (BUILD.md step 1) if it is missing."""
    venv = ROOT / 'work' / 'rocm10-runtime'
    if rocm_runtime_ready():
        return
    print('ROCm runtime missing or incomplete; installing into work/rocm10-runtime (large download) ...')
    subprocess.run([sys.executable, '-m', 'venv', str(venv)], check=True)
    py = str(venv / ('Scripts/python.exe' if IS_WIN else 'bin/python'))
    pkgs = read_rocm_requirements(gfx)
    subprocess.run([py, '-m', 'pip', 'install', '--upgrade', 'pip'], check=True)
    subprocess.run([py, '-m', 'pip', 'install', '--index-url', ROCM_INDEX_URL, *pkgs], check=True)


def find_server(directory: Path) -> Path | None:
    return next(directory.rglob(SERVER_BIN), None)


def _ensure_within(base: Path, target: Path, member_name: str) -> None:
    base_resolved = base.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError:
        raise ValueError(f'Unsafe archive member path (escapes destination): {member_name!r}')


def _safe_extract_zip(archive_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive_path) as z:
        for info in z.infolist():
            member_path = dest_resolved / info.filename
            _ensure_within(dest_resolved, member_path, info.filename)
            # Reject symlinks inside zip archives (Unix mode 0o120000)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                link_target = z.read(info).decode('utf-8', errors='replace')
                if Path(link_target).is_absolute():
                    raise ValueError(f'Unsafe absolute zip symlink: {info.filename!r} -> {link_target!r}')
                _ensure_within(dest_resolved, member_path.parent / link_target, info.filename)
        z.extractall(dest_resolved)


def _safe_extract_tar(archive_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive_path, 'r:*') as t:
        if hasattr(tarfile, 'data_filter'):
            t.extractall(dest_resolved, filter='data')
            return
        for member in t.getmembers():
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ValueError(f'Unsupported tar member type: {member.name!r}')
            member_path = dest_resolved / member.name
            _ensure_within(dest_resolved, member_path, member.name)
            if member.issym():
                if Path(member.linkname).is_absolute():
                    raise ValueError(f'Unsafe absolute tar symlink: {member.name!r} -> {member.linkname!r}')
                _ensure_within(dest_resolved, member_path.parent / member.linkname, member.name)
            elif member.islnk():
                _ensure_within(dest_resolved, dest_resolved / member.linkname, member.name)
        t.extractall(dest_resolved)


def extract_atomic(archive_path: Path, dest: Path) -> None:
    tmp = dest.with_name(dest.name + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        if archive_path.name.endswith('.zip'):
            _safe_extract_zip(archive_path, tmp)
        else:
            _safe_extract_tar(archive_path, tmp)
        if not find_server(tmp):
            sys.exit(f'{SERVER_BIN} not found after extracting {archive_path.name}')
        backup = dest.with_name(dest.name + '.old')
        shutil.rmtree(backup, ignore_errors=True)
        had_dest = dest.exists()
        if had_dest:
            dest.rename(backup)
        try:
            tmp.rename(dest)
        except Exception:
            if had_dest and backup.exists() and not dest.exists():
                backup.rename(dest)
            raise
        if had_dest:
            shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def smoke_test(server_dir: Path, model: str | Path, port: int, timeout: int,
               backend: str = 'rocm', mtp_head: str | Path | None = None) -> tuple[bool, Path]:
    print(f'Smoke test ({backend}) on port {port} ...')
    log = ROOT / 'work' / f'update-smoke-test-{backend}.log'
    slot_dir = ROOT / 'work' / 'slot-cache-test'
    slot_dir.mkdir(parents=True, exist_ok=True)
    env = build_runtime_env(backend, server_dir)
    device = 'Vulkan0' if backend == 'vulkan' else 'ROCm0'
    cmd = [
        str(server_dir / SERVER_BIN),
        '-m', str(model), '--device', device,
        '--host', '127.0.0.1', '--port', str(port),
        '-c', '4096', '-np', '1', '-ngl', '99', '-fa', 'on', '--jinja',
        '-ctk', 'f16', '-ctv', 'f16', '-b', '2048', '-ub', '512',
        '-lm', 'auto', '-lv', '3',
        '--slot-save-path', str(slot_dir),
    ]
    if 'MTP' in Path(model).name or mtp_head or has_embedded_mtp(Path(model)):
        cmd += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']
        if mtp_head:
            cmd += ['-md', str(mtp_head)]
    with open(log, 'w', encoding='utf-8') as log_f:
        proc = subprocess.Popen(
            cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if IS_WIN else 0,
        )
        ok = False
        try:
            deadline = time.time() + timeout
            while time.time() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as r:
                        if r.status == 200:
                            ok = True
                            break
                except OSError:
                    pass
                time.sleep(3)
        finally:
            if proc.poll() is None:
                if IS_WIN:
                    subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True)
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    return ok, log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backend', choices=['rocm', 'vulkan'], default=DEFAULT_BACKEND,
                    help=f'backend to install (default: {DEFAULT_BACKEND})')
    ap.add_argument('--tag', help='release tag to install (default: newest)')
    ap.add_argument('--model', help='model used for the smoke test')
    ap.add_argument('--mtp-head', help='separate MTP head .gguf for the smoke-test model')
    ap.add_argument('--skip-test', action='store_true')
    ap.add_argument('--gfx', default='gfx1152', help='GPU target for the ROCm device package (default: gfx1152, Radeon 860M)')
    ap.add_argument('--test-port', type=int, default=9939)
    ap.add_argument('--test-timeout', type=int, default=300, help='seconds to wait for /health')
    args = ap.parse_args()

    BACKENDS.mkdir(parents=True, exist_ok=True)
    if args.backend == 'rocm':
        ensure_runtime(args.gfx)
    release = find_release(args.tag, args.backend)
    assets = backend_assets(release, args.backend)
    if args.backend == 'rocm':
        asset = next((a for a in assets if 'rocm-10.0' in a['name']), assets[0])  # match repo's ROCm 10.0 runtime
    else:
        asset = assets[0]
    print(f"Release {release['tag_name']} ({args.backend}) -> {asset['name']}")

    archive_name = asset['name']
    folder_name = archive_name[:-len('.tar.gz')] if archive_name.endswith('.tar.gz') else archive_name.removesuffix('.zip')
    dest = BACKENDS / folder_name
    if not (dest.exists() and find_server(dest)):
        archive_path = ROOT / 'work' / archive_name
        try:
            download(asset, archive_path)
            extract_atomic(archive_path, dest)
        finally:
            archive_path.unlink(missing_ok=True)
    server = find_server(dest)
    if not server:
        sys.exit(f"{SERVER_BIN} not found after extracting {asset['name']}")
    relative = server.parent.relative_to(BACKENDS).as_posix()

    cur_file = current_file(args.backend)
    previous = cur_file.read_text(encoding='utf-8').strip() if cur_file.exists() else None
    if not args.skip_test:
        if not args.model or not Path(args.model).is_file():
            sys.exit('Smoke test needs a model: pass --model, or --skip-test.')
        ok, log = smoke_test(server.parent, args.model, args.test_port, args.test_timeout, args.backend, args.mtp_head)
        if not ok:
            print(f'Smoke test FAILED for {release["tag_name"]} ({args.backend}); keeping previous backend ({previous}). See {log}')
            sys.exit(1)
        print('Smoke test passed.')

    cur_file.write_text(relative + '\n', encoding='utf-8')
    print(f'Active {args.backend} backend: {relative}')
    if previous and previous != relative:
        print(f'Previous: {previous} (roll back with --tag, or edit {cur_file})')
        if '-vk-qwen4-' in previous:
            print('Note: the previous backend was the patched build from `llm.py --build-optimal` (faster); '
                  'to switch back, write its name into ' + str(cur_file) + ' or rerun --build-optimal.')


if __name__ == '__main__':
    main()
