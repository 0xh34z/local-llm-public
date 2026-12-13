#!/usr/bin/env python3
"""Cross-platform entry point for local image generation via stable-diffusion.cpp.

Defaults to Chroma1-HD (Apache 2.0, uncensored) tuned for AMD ROCm (gfx1152 / Radeon 860M):
  - Explicit GPU backend (--device ROCm0) with symlink-safe zip extraction & NixOS lib paths
  - Resident GPU weights (no --offload-to-cpu for Chroma; fits in 31 GiB unified memory)
  - --batched-cfg on, --linear-type dit=i8, and --cache-mode easycache (~1.7-2x speedup)

Also supports:
  - `--preset chroma-flash` (Chroma1-HD-Flash, CFG 1.0, 8-10 steps — fastest uncensored)
  - `--preset minimax-h3`   (MiniMax H3-Image, 6 steps, multi-reference editing)

Usage:
    python3 img-gen.py --update                         # download newest stable-diffusion.cpp release
    python3 img-gen.py --list-devices                   # verify ROCm0 / Vulkan0 GPU is detected
    python3 img-gen.py --download-model                 # download Chroma1-HD (DiT + T5-XXL + VAE)
    python3 img-gen.py --preset chroma-flash --download-model  # download fast 8-step Chroma1-Flash
    python3 img-gen.py                                  # start sd-server + Web UI on http://127.0.0.1:9932
    python3 img-gen.py -p "a red fox in falling snow"   # one-shot CLI generation via sd-cli
    python3 img-gen.py --stop                           # stop the running server on --port
"""
import argparse
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

IS_WIN = sys.platform == 'win32'
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / 'models'
WORK_DIR = ROOT / 'work'
BACKENDS_DIR = WORK_DIR / 'sd-backends'
CURRENT_FILE = BACKENDS_DIR / 'current.txt'
SERVER_BIN = 'sd-server.exe' if IS_WIN else 'sd-server'
CLI_BIN = 'sd-cli.exe' if IS_WIN else 'sd-cli'

GITHUB_REPO = 'leejet/stable-diffusion.cpp'
DEFAULT_PRESET = 'chroma'

PRESETS = {
    'chroma': {
        'default_quant': 'Q8_0',        # 9.74 GB (alternatives: Q6_K 7.65 GB, Q5_K_M 6.65 GB, Q4_K_M 5.57 GB)
        'default_enc_quant': 'Q8_0',    # 5.06 GB (alternative: Q4_K_M 2.9 GB)
        'dit_repo': 'silveroxides/Chroma1-HD-GGUF',
        'dit_template': 'Chroma1-HD-{quant}.gguf',
        'enc_flag': '--t5xxl',
        'enc_repo': 'city96/t5-v1_1-xxl-encoder-gguf',
        'enc_template': 't5-v1_1-xxl-encoder-{quant}.gguf',
        'vae_url': 'https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors',
        'vae_name': 'ae.safetensors',
        'steps': 24,
        'cfg_scale': 4.0,
        'sampling_method': 'euler',
        'scheduler': None,
        'sigmas': None,
        'cache_mode': 'easycache',
        'linear_type': 'dit=i8',
        'offload_to_cpu': False,
        'extra_args': ['--model-args', 'chroma_use_dit_mask=false', '--batched-cfg', 'on'],
    },
    'chroma-flash': {
        'default_quant': 'Q8_0',        # 9.74 GB (or Q4_K_M 5.57 GB)
        'default_enc_quant': 'Q8_0',    # 5.06 GB (reuses same T5-XXL + VAE as chroma)
        'dit_repo': 'silveroxides/Chroma1-Flash-GGUF',
        'dit_template': 'Chroma1-HD-Flash-{quant}.gguf',
        'enc_flag': '--t5xxl',
        'enc_repo': 'city96/t5-v1_1-xxl-encoder-gguf',
        'enc_template': 't5-v1_1-xxl-encoder-{quant}.gguf',
        'vae_url': 'https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors',
        'vae_name': 'ae.safetensors',
        'steps': 8,
        'cfg_scale': 1.0,
        'sampling_method': 'heun',
        'scheduler': 'beta',
        'sigmas': None,
        'cache_mode': 'none',
        'linear_type': 'dit=i8',
        'offload_to_cpu': False,
        'extra_args': ['--model-args', 'chroma_use_dit_mask=false'],
    },
    'minimax-h3': {
        'default_quant': 'UD-Q4_K_XL',  # 13.61 GB (alternatives: UD-Q3_K_XL 11.36 GB, UD-Q2_K_XL 8.68 GB)
        'default_enc_quant': 'Q4_K_M',  # 18.22 GB (alternative: Q2_K_M 13.10 GB)
        'dit_repo': 'unsloth/MiniMax-H3-Image-GGUF',
        'dit_template': 'minimax_h3_image_pruned-{quant}.gguf',
        'enc_flag': '--llm',
        'enc_repo': 'leejet/MiniMax-H3-GGUF',
        'enc_template': 'qwen3vl_32b_minimax_h3-{quant}.gguf',
        'vae_url': 'https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/main/vae/diffusion_pytorch_model.safetensors',
        'vae_name': 'minimax_h3_image_vae.safetensors',
        'steps': 6,
        'cfg_scale': 1.0,
        'sampling_method': 'euler',
        'scheduler': None,
        'sigmas': 'minimax-h3-image',
        'cache_mode': 'none',
        'linear_type': 'auto',
        'offload_to_cpu': True,
        'extra_args': ['--rng', 'cpu'],
    },
}


def find_nixos_vulkan_lib_dirs() -> list[Path]:
    """Locate libvulkan.so.1 and Mesa ICD libs on NixOS so libggml-vulkan.so loads cleanly."""
    dirs: list[Path] = []
    nix_store = Path('/nix/store')
    if nix_store.is_dir():
        loaders = sorted(nix_store.glob('*-vulkan-loader-*/lib'), reverse=True)
        for d in loaders:
            if (d / 'libvulkan.so.1').is_file():
                dirs.append(d)
                break
    opengl = Path('/run/opengl-driver/lib')
    if opengl.is_dir():
        dirs.append(opengl)
    return dirs


def build_runtime_env() -> dict[str, str]:
    """Prepend isolated ROCm runtime libraries (and NixOS Vulkan loader on Linux)."""
    env = os.environ.copy()
    venv = WORK_DIR / 'rocm10-runtime'
    if IS_WIN:
        site = venv / 'Lib' / 'site-packages'
        lib_dirs = [site / '_rocm_sdk_core' / 'bin', site / '_rocm_sdk_libraries' / 'bin']
        var = 'PATH'
    else:
        sites = list((venv / 'lib').glob('python*/site-packages')) if (venv / 'lib').is_dir() else []
        lib_dirs = [sites[0] / '_rocm_sdk_core' / 'lib', sites[0] / '_rocm_sdk_libraries' / 'lib'] if sites else []
        lib_dirs += find_nixos_vulkan_lib_dirs()
        var = 'LD_LIBRARY_PATH'
    existing = [str(d) for d in lib_dirs if d.is_dir()]
    if existing:
        env[var] = os.pathsep.join(existing + ([env[var]] if env.get(var) else []))
    return env


def pid_file(port: int) -> Path:
    return WORK_DIR / f'sd-server.{port}.pid'


def download_file(url: str, dest: Path) -> None:
    """Resumable HTTP download into `dest`."""
    part = dest.with_name(dest.name + '.part')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f'Already present: {dest}')
        return
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={'User-Agent': 'local-llm-img-gen'})
    if have:
        req.add_header('Range', f'bytes={have}-')
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:
            part.replace(dest)
            print(f'Done: {dest}')
            return
        sys.exit(f'Download failed: HTTP {e.code} for {url}')
    if have and resp.status != 206:
        have = 0
    total = int(resp.headers.get('Content-Length', 0)) + have
    size_str = f' ({total / 1e9:.2f} GB)' if total >= 1e8 else (f' ({total / 1e6:.1f} MB)' if total else '')
    print(f'Downloading {url}\n -> {dest}{size_str}')
    done = have
    with resp, open(part, 'ab' if have else 'wb') as f:
        while chunk := resp.read(8 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                unit = 'GB' if total >= 1e8 else 'MB'
                div = 1e9 if unit == 'GB' else 1e6
                print(
                    f'\r{done / div:6.2f} / {total / div:.2f} {unit} ({100 * done / total:5.1f}%)',
                    end='',
                    flush=True,
                )
    print()
    part.replace(dest)
    print(f'Done: {dest}')


def extract_zip_preserving_symlinks(zip_path: Path, dest_dir: Path) -> None:
    """Extract zip archive while preserving Unix symlinks and executable permissions."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = dest_dir / info.filename
            mode = info.external_attr >> 16
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not IS_WIN and stat.S_ISLNK(mode):
                link_target = zf.read(info).decode('utf-8')
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(link_target, target)
            else:
                with zf.open(info) as src, open(target, 'wb') as dst:
                    shutil.copyfileobj(src, dst)
                if not IS_WIN and mode:
                    target.chmod(mode & 0o777)


def preset_files(preset_name: str, quant: str | None, enc_quant: str | None) -> tuple[str, str, str]:
    cfg = PRESETS[preset_name]
    dit_name = cfg['dit_template'].format(quant=quant or cfg['default_quant'])
    enc_name = cfg['enc_template'].format(quant=enc_quant or cfg['default_enc_quant'])
    vae_name = cfg['vae_name']
    return dit_name, enc_name, vae_name


def download_models(preset_name: str, quant: str | None, enc_quant: str | None) -> None:
    """Download DiT, text encoder, and VAE for the selected preset into models/."""
    cfg = PRESETS[preset_name]
    dit_name, enc_name, vae_name = preset_files(preset_name, quant, enc_quant)
    files = [
        (
            f'https://huggingface.co/{cfg["dit_repo"]}/resolve/main/{dit_name}',
            MODELS_DIR / 'diffusion_models' / dit_name,
        ),
        (
            f'https://huggingface.co/{cfg["enc_repo"]}/resolve/main/{enc_name}',
            MODELS_DIR / 'text_encoders' / enc_name,
        ),
        (
            cfg['vae_url'],
            MODELS_DIR / 'vae' / vae_name,
        ),
    ]
    for url, dest in files:
        download_file(url, dest)


def update_backend(backend: str, tag: str | None) -> None:
    """Download and activate a prebuilt stable-diffusion.cpp release."""
    api_url = (
        f'https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{tag}'
        if tag
        else f'https://api.github.com/repos/{GITHUB_REPO}/releases/latest'
    )
    req = urllib.request.Request(api_url, headers={'User-Agent': 'local-llm-img-gen'})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        sys.exit(f'Failed to fetch release metadata ({api_url}): HTTP {e.code}')

    os_token = 'win' if IS_WIN else 'Linux'
    arch_token = 'x64' if IS_WIN else 'x86_64'
    assets = release.get('assets', [])

    def matches(name: str) -> bool:
        low = name.lower()
        if not low.endswith('.zip') or low.startswith('cudart'):
            return False
        if os_token.lower() not in low or arch_token.lower() not in low:
            return False
        if backend == 'cpu':
            return not any(k in low for k in ('rocm', 'vulkan', 'cuda'))
        return backend in low

    matched = [a for a in assets if matches(a['name'])]
    if not matched:
        avail = '\n  '.join(a['name'] for a in assets)
        sys.exit(f'No matching {os_token}/{backend} asset in {release.get("tag_name")}.\nAvailable:\n  {avail}')

    asset = matched[0]
    folder_name = Path(asset['name']).stem
    dest_dir = BACKENDS_DIR / folder_name
    zip_path = BACKENDS_DIR / asset['name']

    if dest_dir.is_dir() and any(dest_dir.rglob(SERVER_BIN)):
        print(f'Backend already installed: {dest_dir}')
    else:
        download_file(asset['browser_download_url'], zip_path)
        print(f'Extracting to {dest_dir} ...')
        extract_zip_preserving_symlinks(zip_path, dest_dir)
        zip_path.unlink(missing_ok=True)
        if not IS_WIN:
            for name in (SERVER_BIN, CLI_BIN):
                for exe in dest_dir.rglob(name):
                    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    BACKENDS_DIR.mkdir(parents=True, exist_ok=True)
    CURRENT_FILE.write_text(folder_name + '\n', encoding='utf-8')
    print(f'Active backend set to: {folder_name}')


def resolve_binary(binary_name: str, backend_dir: str | None) -> Path:
    """Locate sd-server or sd-cli from --backend-dir, current.txt, or PATH."""
    search_dirs: list[Path] = []
    if backend_dir:
        search_dirs.append(Path(backend_dir).expanduser().resolve())
    elif CURRENT_FILE.is_file():
        rel = CURRENT_FILE.read_text(encoding='utf-8').strip()
        if rel:
            search_dirs.append(BACKENDS_DIR / rel)

    for d in search_dirs:
        direct = d / binary_name
        if direct.is_file():
            return direct
        nested = next((p for p in d.rglob(binary_name) if p.is_file()), None)
        if nested:
            return nested

    if on_path := shutil.which(binary_name):
        return Path(on_path)

    sys.exit(
        f'No {binary_name} found in {BACKENDS_DIR} or PATH.\n'
        'Run `python3 img-gen.py --update` (or `--update --backend vulkan`), or pass --backend-dir.'
    )


def resolve_component(explicit: str | None, subdir: str, preferred_name: str) -> Path | None:
    if explicit:
        return Path(explicit).expanduser().resolve()
    candidate = MODELS_DIR / subdir / preferred_name
    if candidate.is_file():
        return candidate.resolve()
    return None


def infer_default_device(exe: Path) -> str:
    low = str(exe).lower()
    if 'rocm' in low or 'hip' in low:
        return 'ROCm0'
    if 'vulkan' in low:
        return 'Vulkan0'
    return ''


def stop_server(port: int) -> None:
    """Stop a running sd-server on `port`."""
    pf = pid_file(port)
    if not pf.is_file():
        print(f'No PID file found at {pf}.')
        return
    pid = int(pf.read_text(encoding='utf-8').strip())
    try:
        if IS_WIN:
            subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], check=True, capture_output=True)
        else:
            os.kill(pid, signal.SIGTERM)
        print(f'Stopped sd-server PID {pid} on port {port}.')
    except (ProcessLookupError, subprocess.CalledProcessError):
        print(f'sd-server PID {pid} is no longer running.')
    finally:
        pf.unlink(missing_ok=True)


def build_model_args(args: argparse.Namespace, exe: Path, required: bool) -> list[str]:
    """Build preset model, GPU device, and tuned sampler/cache flags."""
    cfg = PRESETS[args.preset]
    dit_name, enc_name, vae_name = preset_files(args.preset, args.quant, args.encoder_quant)

    dit = resolve_component(args.diffusion_model, 'diffusion_models', dit_name)
    enc = resolve_component(args.text_encoder, 'text_encoders', enc_name)
    vae = resolve_component(args.vae, 'vae', vae_name)

    missing = [
        label for label, path in (('diffusion model', dit), (f'text encoder ({cfg["enc_flag"]})', enc), ('VAE', vae))
        if not path or not path.is_file()
    ]
    if missing:
        if required:
            hint = f'python3 img-gen.py --preset {args.preset} --download-model'
            if args.quant:
                hint += f' --quant {args.quant}'
            if args.encoder_quant:
                hint += f' --encoder-quant {args.encoder_quant}'
            sys.exit(f'Missing model file(s): {", ".join(missing)}.\nRun `{hint}`.')
        return []

    steps = args.steps if args.steps is not None else cfg['steps']
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else cfg['cfg_scale']
    sampling_method = args.sampling_method or cfg['sampling_method']
    scheduler = args.scheduler if args.scheduler is not None else cfg['scheduler']
    sigmas = args.sigmas if args.sigmas is not None else cfg['sigmas']
    cache_mode = args.cache_mode if args.cache_mode is not None else cfg['cache_mode']
    linear_type = args.linear_type if args.linear_type is not None else cfg['linear_type']
    device = args.device if args.device is not None else infer_default_device(exe)

    offload = cfg['offload_to_cpu']
    if args.offload:
        offload = True
    elif args.no_offload:
        offload = False

    cmd = [
        '--diffusion-model', str(dit),
        cfg['enc_flag'], str(enc),
        '--vae', str(vae),
        '--cfg-scale', str(cfg_scale),
        '--steps', str(steps),
        '--sampling-method', sampling_method,
        *cfg['extra_args'],
    ]
    if device:
        cmd += ['--backend', device]
    if scheduler:
        cmd += ['--scheduler', scheduler]
    if sigmas:
        cmd += ['--sigmas', sigmas]
    if linear_type and linear_type != 'auto':
        cmd += ['--linear-type', linear_type]
    if cache_mode and cache_mode != 'none':
        cmd += ['--cache-mode', cache_mode]
        if args.cache_option:
            cmd += ['--cache-option', args.cache_option]
    if offload:
        cmd.append('--offload-to-cpu')
    if args.max_vram:
        cmd += ['--max-vram', str(args.max_vram)]
    return cmd


def list_devices(args: argparse.Namespace) -> int:
    exe = resolve_binary(CLI_BIN, args.backend_dir)
    return subprocess.call([str(exe), '--list-devices'], env=build_runtime_env())


def run_server(args: argparse.Namespace) -> int:
    """Launch sd-server with its built-in Web UI and tee output to log."""
    exe = resolve_binary(SERVER_BIN, args.backend_dir)
    env = build_runtime_env()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ('diffusion_models', 'text_encoders', 'vae', 'checkpoints', 'loras'):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        '--listen-ip', args.host,
        '--listen-port', str(args.port),
        '--model-dir', str(MODELS_DIR),
    ]
    if not args.no_preload:
        model_args = build_model_args(args, exe, required=False)
        if model_args:
            cmd += model_args
        else:
            device = args.device if args.device is not None else infer_default_device(exe)
            if device:
                cmd += ['--backend', device]
            print(
                f'Preset "{args.preset}" files not all present yet; starting Web UI with --model-dir only.\n'
                f'Run `python3 img-gen.py --preset {args.preset} --download-model` to download them.'
            )
    else:
        device = args.device if args.device is not None else infer_default_device(exe)
        if device:
            cmd += ['--backend', device]

    log_path = Path(args.log_path) if args.log_path else ROOT / 'outputs' / 'sd-server.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Starting {exe.name} ({args.preset}) -> Web UI at http://{args.host}:{args.port}/ (log: {log_path})')

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pid_file(args.port).write_text(str(proc.pid), encoding='utf-8')
    try:
        with open(log_path, 'w', encoding='utf-8') as log_f:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log_f.write(line)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return proc.wait()
    finally:
        pid_file(args.port).unlink(missing_ok=True)


def run_cli(args: argparse.Namespace) -> int:
    """Run one-shot image generation via sd-cli."""
    exe = resolve_binary(CLI_BIN, args.backend_dir)
    env = build_runtime_env()
    cmd = [
        str(exe),
        *build_model_args(args, exe, required=True),
        '-p', args.prompt,
        '-W', str(args.width),
        '-H', str(args.height),
        '-o', args.output,
    ]
    if args.negative_prompt:
        cmd += ['-n', args.negative_prompt]
    for ref in args.ref_image or []:
        cmd += ['-r', str(Path(ref).expanduser().resolve())]
    if args.seed is not None:
        cmd += ['-s', str(args.seed)]

    print(f'Generating {args.width}x{args.height} ({args.preset}) -> {args.output}')
    return subprocess.call(cmd, env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=list(PRESETS), default=DEFAULT_PRESET,
                    help=f'model preset (default: {DEFAULT_PRESET})')
    ap.add_argument('--update', action='store_true', help='download and activate latest stable-diffusion.cpp release')
    ap.add_argument('--backend', choices=['rocm', 'vulkan', 'cpu'], default='rocm',
                    help='backend build for --update (default: rocm)')
    ap.add_argument('--tag', help='specific GitHub release tag for --update')
    ap.add_argument('--list-devices', action='store_true', help='list detected ggml GPU devices and exit')
    ap.add_argument('--download-model', action='store_true', help='download model files for --preset into models/')
    ap.add_argument('--quant', help='DiT quant override (chroma/chroma-flash: Q8_0; minimax-h3: UD-Q4_K_XL)')
    ap.add_argument('--encoder-quant', help='text encoder quant override (chroma: Q8_0; minimax-h3: Q4_K_M)')
    ap.add_argument('--stop', action='store_true', help='stop the running sd-server on --port')

    # Server options
    ap.add_argument('--host', default='127.0.0.1', help='listen IP for sd-server (default: 127.0.0.1)')
    ap.add_argument('--port', type=int, default=9932, help='listen port for sd-server (default: 9932)')
    ap.add_argument('--no-preload', action='store_true',
                    help='start Web UI without preloading a model (pick any model in the UI)')
    ap.add_argument('--backend-dir', help='directory containing sd-server / sd-cli')
    ap.add_argument('--device', help='ggml device override (default: auto ROCm0/Vulkan0 from active backend)')
    ap.add_argument('--log-path', help='server log file path (default: outputs/sd-server.log)')

    # Model / memory / performance overrides
    ap.add_argument('--diffusion-model', help='override path to diffusion model .gguf/.safetensors')
    ap.add_argument('--text-encoder', help='override path to text encoder (--t5xxl / --llm)')
    ap.add_argument('--vae', help='override path to VAE .safetensors')
    ap.add_argument('--offload', action='store_true', help='force --offload-to-cpu')
    ap.add_argument('--no-offload', action='store_true', help='disable --offload-to-cpu')
    ap.add_argument('--max-vram', type=int, help='cap VRAM usage in GB (passed as --max-vram)')
    ap.add_argument('--linear-type', help='linear compute type (default: dit=i8 for chroma, auto for minimax-h3)')
    ap.add_argument('--cache-mode', choices=['none', 'easycache', 'spectrum', 'taylorseer', 'dbcache'],
                    help='DiT step caching mode (default: easycache for chroma, none for chroma-flash/minimax-h3)')
    ap.add_argument('--cache-option', help='extra --cache-option key=value pairs (e.g. threshold=0.25)')
    ap.add_argument('--steps', type=int, help='override sampling steps (chroma: 24, chroma-flash: 8, minimax-h3: 6)')
    ap.add_argument('--cfg-scale', type=float, help='override CFG scale (chroma: 4.0, chroma-flash/minimax-h3: 1.0)')
    ap.add_argument('--sampling-method', help='override sampler (chroma: euler, chroma-flash: heun)')
    ap.add_argument('--scheduler', help='override sigma scheduler (chroma-flash: beta)')
    ap.add_argument('--sigmas', help='override sigma preset')

    # One-shot CLI mode
    ap.add_argument('-p', '--prompt', help='run one-shot generation with sd-cli instead of starting sd-server')
    ap.add_argument('-n', '--negative-prompt', help='negative prompt for --prompt')
    ap.add_argument('-o', '--output', default='output.png', help='output image path for --prompt (default: output.png)')
    ap.add_argument('-W', '--width', type=int, default=1024, help='image width for --prompt (default: 1024)')
    ap.add_argument('-H', '--height', type=int, default=1024, help='image height for --prompt (default: 1024)')
    ap.add_argument('-r', '--ref-image', action='append', help='reference image(s) for editing (repeatable)')
    ap.add_argument('-s', '--seed', type=int, help='random seed for --prompt')
    args = ap.parse_args()

    if args.update:
        update_backend(args.backend, args.tag)
        return
    if args.list_devices:
        raise SystemExit(list_devices(args))
    if args.download_model:
        download_models(args.preset, args.quant, args.encoder_quant)
        return
    if args.stop:
        stop_server(args.port)
        return
    if args.prompt:
        raise SystemExit(run_cli(args))

    raise SystemExit(run_server(args))


if __name__ == '__main__':
    main()
