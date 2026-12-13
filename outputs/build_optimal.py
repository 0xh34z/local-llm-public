#!/usr/bin/env python3
"""Build the optimal llama.cpp Vulkan backend for llm.py (Linux).

Checks out upstream llama.cpp at a pinned commit, applies the patches from outputs/qwen4-linux-round/
(upstream Vulkan PRs, IQ row-group shaders, adaptive MTP draft length), builds with Vulkan + native CPU
flags, installs into work/backends/<BACKEND_NAME>, smoke-tests it and makes it the active Vulkan backend.

On NixOS (or any system with `nix`), a missing toolchain or Vulkan header is pulled in automatically
via `nix shell` (pass --nixpkgs-ref to pin a specific nixpkgs revision if needed).
Elsewhere install: cmake, ninja, a C++ compiler, glslc (shaderc) and the Vulkan headers/loader, e.g.
    sudo apt install cmake ninja-build g++ glslc libvulkan-dev        # Debian/Ubuntu
    sudo dnf install cmake ninja-build gcc-c++ glslc vulkan-devel      # Fedora

Usage:
    python3 llm.py --build-optimal                         # same as running this script
    python3 outputs/build_optimal.py [--jobs N] [--no-activate] [--skip-test] [--model PATH]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
from outputs import update_backend  # noqa: E402
from outputs.llm_common import missing_shards  # noqa: E402

REPO_URL = 'https://github.com/ggml-org/llama.cpp.git'
BASE_COMMIT = 'e73bdeb3436c60a96ed02f8649078298ee5deea1'
PATCH_DIR = ROOT / 'outputs' / 'qwen4-linux-round'
PATCHES = [  # applied in this order
    'vk-qwen4-prs.patch',           # upstream Vulkan PRs #34419 #34261 #34442 #34476
    'vk-qwen4-prs-round2.patch',    # upstream #34454 (UMA upload), #34202 (shared draft buf), #31031 (draft vocab)
    'vk-iq-rowgroup.patch',         # local: row-group MMV shaders for IQ types / small-k MoE matrices
    'server-adaptive-draft.patch',  # local: adaptive MTP draft length (LLAMA_SPEC_ADAPTIVE=0 disables)
    'vk-iq-cm1-mmvq.patch',         # local: IQ2/IQ3 WMMA coopmat1 prefill, dp4a MMVQ, Q8_0 hoist, RDNA3 tuning
    'vk-round5-fusion-grouped-mmid.patch',  # local: weighted MoE multi-add + strided sigmoid-mul fusion, grouped
                                            # MUL_MAT_ID MMVQ for batch 2..8 (GGML_VK_NO_GROUPED_MMID=1 disables)
    'vk-round6-gdn-cache-chunked.patch',    # local: DeltaNet state written straight into the recurrent cache
                                            # (GGML_VK_NO_GDN_CACHE_FUSION=1 disables) + 128-token chunked scan
                                            # for long ubatches (GGML_VK_GDN_CHUNK=0 disables); bit-exact
]
BACKEND_NAME = f'llama-{BASE_COMMIT[:7]}-vk-qwen4-round6'
TARGETS = ['llama-server', 'llama-bench', 'llama-perplexity', 'llama-tokenize']
BUILD_ROOT = llm.WORK_DIR / 'llama.cpp-optimal'
SRC, BUILD = BUILD_ROOT / 'src', BUILD_ROOT / 'build'

NIX_TOOLS = ['cmake', 'ninja', 'gcc', 'shaderc', 'glslang', 'vulkan-headers', 'vulkan-loader', 'pkg-config', 'git']
NIX_PREFIXES = ['vulkan-headers', 'vulkan-loader', 'spirv-headers']
IN_NIX = 'LLM_BUILD_IN_NIX'


def run(cmd: list[str | Path], cwd: Path | None = None, **kw) -> None:
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, **kw)


def has_vulkan_headers() -> bool:
    """Return True if Vulkan C/C++ headers are discoverable via pkg-config, CMAKE_PREFIX_PATH, or standard dirs."""
    if shutil.which('pkg-config'):
        res = subprocess.run(['pkg-config', '--exists', 'vulkan'], capture_output=True)
        if res.returncode == 0:
            return True
    include_roots: list[Path] = [Path('/usr/include'), Path('/usr/local/include')]
    for env_var in ('CMAKE_PREFIX_PATH', 'CPATH', 'CPLUS_INCLUDE_PATH'):
        raw = os.environ.get(env_var, '')
        for entry in raw.split(os.pathsep):
            if not entry:
                continue
            p = Path(entry)
            include_roots.extend([p, p / 'include'])
    return any((root / 'vulkan' / 'vulkan.h').is_file() for root in include_roots)


def missing_tools() -> list[str]:
    need = {'cmake': ['cmake'], 'ninja': ['ninja', 'ninja-build'], 'glslc': ['glslc'],
            'c++ compiler': ['c++', 'g++', 'clang++'], 'git': ['git']}
    missing = [name for name, alts in need.items() if not any(shutil.which(a) for a in alts)]
    if not has_vulkan_headers():
        missing.append('vulkan headers (libvulkan-dev / vulkan-headers)')
    return missing


def ensure_toolchain(nixpkgs_ref: str = 'nixpkgs') -> None:
    missing = missing_tools()
    if not missing:
        return
    if shutil.which('nix') and not os.environ.get(IN_NIX):
        print(f'Missing {", ".join(missing)}; re-running inside `nix shell` (first time downloads the toolchain).')
        out = subprocess.run(['nix', 'build', '--no-link', '--print-out-paths',
                              *[f'{nixpkgs_ref}#{p}' for p in NIX_PREFIXES]],
                             check=True, capture_output=True, text=True).stdout.split()
        # gcc-ar/gcc-ranlib (needed for LTO) live in the unwrapped compiler, not in the gcc wrapper
        cc = subprocess.run(['nix', 'build', '--no-link', '--print-out-paths', f'{nixpkgs_ref}#gcc.cc'],
                            check=True, capture_output=True, text=True).stdout.split()
        gcc_bin = next((Path(d) / 'bin' for d in cc if (Path(d) / 'bin' / 'gcc-ar').is_file()), None)
        env = dict(os.environ, **{IN_NIX: '1', 'CMAKE_PREFIX_PATH': os.pathsep.join(out)})
        if gcc_bin:
            env['LLM_GCC_BIN'] = str(gcc_bin)
        cmd = ['nix', 'shell', *[f'{nixpkgs_ref}#{p}' for p in NIX_TOOLS], '--command',
               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(cmd, env=env))
    sys.exit(f'Missing build tools: {", ".join(missing)}. See the header of {Path(__file__).name} for install commands.')


def prepare_source() -> None:
    if not (SRC / '.git').is_dir():
        BUILD_ROOT.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone', '--filter=blob:none', '--no-checkout', REPO_URL, SRC])
    have = subprocess.run(['git', 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'], cwd=SRC, capture_output=True)
    if have.returncode != 0:
        run(['git', 'fetch', 'origin'], cwd=SRC)
    run(['git', 'checkout', '-f', '--detach', BASE_COMMIT], cwd=SRC)
    run(['git', 'clean', '-fdxq'], cwd=SRC)
    for p in PATCHES:
        patch_path = PATCH_DIR / p
        if not patch_path.is_file():
            sys.exit(f'Missing patch file: {patch_path}')
        run(['git', 'apply', '--whitespace=nowarn', patch_path], cwd=SRC)


def lto_flags() -> list[str]:
    """LTO needs gcc-ar/gcc-ranlib (or a non-GCC toolchain that handles it); otherwise build without LTO."""
    gcc_bin = os.environ.get('LLM_GCC_BIN')
    ar = str(Path(gcc_bin) / 'gcc-ar') if gcc_bin else shutil.which('gcc-ar')
    ranlib = str(Path(gcc_bin) / 'gcc-ranlib') if gcc_bin else shutil.which('gcc-ranlib')
    if ar and ranlib:
        return ['-DGGML_LTO=ON'] + [f'-DCMAKE_{lang}_COMPILER_{t}={v}' for lang in ('C', 'CXX')
                                    for t, v in (('AR', ar), ('RANLIB', ranlib))]
    print('gcc-ar not found; building without LTO (slightly slower CPU-side code, GPU kernels unaffected).')
    return ['-DGGML_LTO=OFF']


def _ninja_flags() -> list[str]:
    if shutil.which('ninja'):
        return []
    if alt := shutil.which('ninja-build'):
        return [f'-DCMAKE_MAKE_PROGRAM={alt}']
    return []


def build(jobs: int) -> None:
    run(['cmake', '-S', SRC, '-B', BUILD, '-G', 'Ninja', '--fresh', *_ninja_flags(),
         '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=ON',
         '-DGGML_VULKAN=ON', '-DGGML_NATIVE=ON', *lto_flags(),
         '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_OPENSSL=OFF',
         '-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON', '-DCMAKE_INSTALL_RPATH=$ORIGIN'])
    run(['cmake', '--build', BUILD, '--target', *TARGETS, '-j', str(jobs)])


def install() -> Path:
    dest = llm.BACKENDS_DIR / BACKEND_NAME
    tmp = dest.with_name(dest.name + '.tmp')
    backup = dest.with_name(dest.name + '.old')
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(backup, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        bin_dir = BUILD / 'bin'
        for f in sorted(bin_dir.iterdir()):
            if f.name in TARGETS or (f.name.startswith('lib') and '.so' in f.name):
                shutil.copy2(f, tmp / f.name, follow_symlinks=False)
        for t in TARGETS:
            if not (tmp / t).is_file():
                sys.exit(f'Build output missing: {bin_dir / t}')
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
        return dest
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def smoke_test(dest: Path, model_path: Path | None = None, test_port: int = 9939, test_timeout: int = 300) -> None:
    env = llm.build_runtime_env('vulkan', dest)
    res = subprocess.run([str(dest / 'llama-server'), '--list-devices'], env=env,
                         capture_output=True, text=True, timeout=120)
    out = res.stdout + res.stderr
    if res.returncode != 0 or 'Vulkan0' not in out:
        sys.exit(f'Smoke test failed (exit {res.returncode}); no Vulkan0 device:\n{out[-2000:]}')
    if not llm.backend_supports_draft_vocab(dest):
        sys.exit('Smoke test failed: built llama-server lacks --spec-draft-vocab (patches not applied?).')
    print('Device check OK:', next(l.strip() for l in out.splitlines() if 'Vulkan0' in l))

    if model_path and model_path.is_file() and not missing_shards(model_path):
        ok, log = update_backend.smoke_test(dest, model_path, test_port, test_timeout, backend='vulkan')
        if not ok:
            sys.exit(f'Model load smoke test FAILED for {dest.name}; see {log}')
        print(f'Model load smoke test OK ({model_path.name}).')
    else:
        print('Note: no complete local model found for load smoke test; verified device + patch flags only.')


def main() -> None:
    if llm.IS_WIN:
        sys.exit('build_optimal.py targets Linux/Vulkan. On Windows use `.\\llm.ps1 -Update` (see BUILD.md).')
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 8)
    ap.add_argument('--no-activate', action='store_true', help='install but keep the current Vulkan backend active')
    ap.add_argument('--skip-test', action='store_true', help='skip post-build smoke tests')
    ap.add_argument('--model', help='GGUF model path for the post-build server load smoke test')
    ap.add_argument('--test-port', type=int, default=9939)
    ap.add_argument('--test-timeout', type=int, default=300)
    ap.add_argument('--nixpkgs-ref', default='nixpkgs', help='flake ref for nix shell toolchain (default: nixpkgs)')
    args = ap.parse_args()

    ensure_toolchain(args.nixpkgs_ref)
    prepare_source()
    build(args.jobs)
    dest = install()
    if not args.skip_test:
        candidate_model = Path(args.model).expanduser().resolve() if args.model else None
        if candidate_model is None:
            try:
                candidate_model = llm.resolve_model(None)
            except SystemExit:
                candidate_model = None
        smoke_test(dest, candidate_model, args.test_port, args.test_timeout)

    current = llm.current_backend_file('vulkan')
    current.parent.mkdir(parents=True, exist_ok=True)
    previous = current.read_text(encoding='utf-8').strip() if current.is_file() else ''
    if args.no_activate:
        print(f'Installed {dest.name} (not activated). Use: python3 llm.py --backend-dir {dest.name}')
        return
    current.write_text(dest.name + '\n', encoding='utf-8')
    print(f'Installed and activated {dest.name}.')
    if previous and previous != dest.name:
        print(f'Previous Vulkan backend: {previous} (roll back: python3 llm.py --backend-dir {previous})')


if __name__ == '__main__':
    main()
