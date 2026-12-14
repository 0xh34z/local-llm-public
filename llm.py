#!/usr/bin/env python3
"""Cross-platform entry point for the local llama.cpp server (Windows & Linux).

Usage:
    python llm.py                         # start the server (Linux default: Vulkan RADV, MTP 3, -ub 256)
    python llm.py --backend rocm          # force ROCm/HIP backend instead of Vulkan
    python llm.py --download-model        # download the recommended model into models/
    python llm.py --update                # install newest release for --backend, smoke-test, activate
    python llm.py --update --tag b13171   # install a specific release
    python3 llm.py --build-optimal        # Linux: build the patched llama.cpp Vulkan backend (fastest), activate
    python llm.py --stop                  # stop the running server when idle
    python llm.py --slot save             # save slot 0 to work/slot-cache/pi-session.bin
    python llm.py --slot restore          # restore slot 0 from work/slot-cache/pi-session.bin
    python llm.py --list-devices          # list detected GPU devices
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outputs.llm_common import (  # noqa: E402
    BACKENDS_DIR,
    CURRENT_FILE,
    DEFAULT_BACKEND,
    IS_WIN,
    MODELS_DIR,
    SERVER_BIN,
    WORK_DIR,
    build_runtime_env,
    current_backend_file,
    find_nixos_vulkan_lib_dirs,
    has_embedded_mtp,
    list_models,
    missing_shards,
    model_shards,
)

# File name of a specific model in models/. Leave empty to auto-select the only model there.
# GSQ-RCO IQ3_XXS (15.5 GB) beat UD-Q4_K_XL (24.7 GB) on both local perplexity and decode speed (+17-20%);
# pass --model models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf to switch back anytime.
MODEL_NAME = 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
# Separate MTP draft head for MODEL_NAME (in models/). Used automatically with that model only, when the
# model file has no embedded MTP head (i.e. 'MTP' not in its name). Empty = none. Override with --mtp-head.
MTP_HEAD_NAME = ''
# MODEL_NAME carries its own MTP layer (blk.40.nextn.*). Sharded GGUFs are named -00001-of-00002, so the
# file name cannot signal MTP; this flag (plus full GGUF KV inspection) lets `--speculative auto` enable it.
MTP_BUILT_IN = True
# Trimmed MTP draft vocabulary (llama.cpp PR #31031, --spec-draft-vocab): the draft head only scores the ~48K
# most common English/code/Dutch tokens instead of the full LM head. Same greedy output, +14-17% decode.
# Token ids are tokenizer-specific, so it is only used for models whose file name starts with DRAFT_VOCAB_MODELS,
# and only when the backend supports it (python3 llm.py --build-optimal). Empty or --draft-vocab '' disables it.
DRAFT_VOCAB = ROOT / 'vocab' / 'qwen4-en-code-nl48.json'
DRAFT_VOCAB_MODELS = ('Qwen4-',)


def resolve_model(explicit: str | None) -> Path | None:
    """Resolve the GGUF model path from --model, LLM_MODEL_PATH, or models/."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    if env_path := os.environ.get('LLM_MODEL_PATH'):
        return Path(env_path).expanduser().resolve()
    if MODEL_NAME:
        return (MODELS_DIR / MODEL_NAME).resolve()
    models = list_models(MODELS_DIR)
    if len(models) == 1:
        return models[0].resolve()
    if len(models) > 1:
        names = ', '.join(p.name for p in models)
        sys.exit(f'Several models in {MODELS_DIR} ({names}); pass --model or set MODEL_NAME in llm.py.')
    return None


def resolve_mtp_head(explicit: str | None, model_path: Path | None) -> Path | None:
    """Find a separate MTP head file for the model, or None."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    if model_path and MTP_HEAD_NAME and model_path.name == MODEL_NAME and 'MTP' not in model_path.name:
        head = MODELS_DIR / MTP_HEAD_NAME
        if head.is_file():
            return head.resolve()
    return None


def resolve_server(backend_dir: str | None, backend: str = 'rocm') -> Path:
    """Find llama-server executable from --backend-dir, current*.txt, or PATH."""
    if backend_dir:
        exe = Path(backend_dir).expanduser().resolve() / SERVER_BIN
        if not exe.is_file() and (BACKENDS_DIR / backend_dir / SERVER_BIN).is_file():
            exe = BACKENDS_DIR / backend_dir / SERVER_BIN  # bare name of a dir in work/backends/
        if not exe.is_file():
            sys.exit(f'Missing server binary: {exe}')
        return exe
    cur_file = current_backend_file(backend)
    if cur_file.is_file():
        rel = cur_file.read_text(encoding='utf-8').strip()
        if rel:
            exe = BACKENDS_DIR / Path(rel.replace('\\', '/')) / SERVER_BIN
            if exe.is_file():
                return exe
    if backend == 'rocm':
        fallback = BACKENDS_DIR / 'llama-b11888-bin-win-rocm-10.0-x64' / SERVER_BIN
        if fallback.is_file():
            return fallback
    if on_path := shutil.which(SERVER_BIN):
        return Path(on_path)
    sys.exit(
        f'No {backend} {SERVER_BIN} found in {BACKENDS_DIR} or PATH.\n'
        f'Run `python llm.py --update --backend {backend}`, pass --backend-dir, or install llama-server on PATH.'
    )


def pid_file(port: int) -> Path:
    return WORK_DIR / f'llama-server.{port}.pid'


def runtime_meta_file(port: int) -> Path:
    return WORK_DIR / f'llama-server.{port}.json'


def http_json(url: str, method: str = 'GET', body: dict | None = None, timeout: int = 20):
    data = json.dumps(body).encode('utf-8') if body is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _pid_is_llama_server(pid: int, port: int | None = None) -> bool | None:
    """Verify PID still refers to llama-server. Returns False if dead/different, None if unverifiable."""
    if pid <= 0:
        return False
    if IS_WIN:
        try:
            res = subprocess.run(
                ['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'],
                capture_output=True, text=True, timeout=10,
            )
            if res.returncode != 0:
                return None
            out = res.stdout.strip()
            if not out or out.startswith('INFO:'):
                return False
            return 'llama-server.exe' in out.lower()
        except OSError:
            return None
    proc_dir = Path(f'/proc/{pid}')
    if not proc_dir.exists():
        return False
    try:
        cmdline = (proc_dir / 'cmdline').read_bytes().split(b'\x00')
        args = [a.decode('utf-8', errors='replace') for a in cmdline if a]
    except OSError:
        return False
    if not args:
        return False
    if Path(args[0]).name != 'llama-server':
        return False
    if port is not None and '--port' in args:
        idx = args.index('--port')
        if idx + 1 < len(args) and args[idx + 1] != str(port):
            return False
    return True


def _cmdline_flag(args: list[str], flag: str) -> str | None:
    for i, item in enumerate(args):
        if item == flag and i + 1 < len(args):
            return args[i + 1]
    return None


def _read_running_server_flags(port: int) -> dict[str, str | None]:
    """Read KV/batch/speculative settings for the server on `port` from launch metadata or /proc."""
    meta_path = runtime_meta_file(port)
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            pid = meta.get('pid')
            if isinstance(pid, int) and _pid_is_llama_server(pid, port) is not False:
                return {
                    '-ctk': meta.get('-ctk'),
                    '-ctv': meta.get('-ctv'),
                    '-b': meta.get('-b'),
                    '-ub': meta.get('-ub'),
                    '--spec-type': meta.get('--spec-type'),
                    '--spec-draft-n-max': meta.get('--spec-draft-n-max'),
                }
        except (OSError, json.JSONDecodeError):
            pass

    if not IS_WIN:
        pf = pid_file(port)
        if pf.is_file():
            try:
                pid = int(pf.read_text(encoding='utf-8').strip())
                raw = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\x00')
                argv = [a.decode('utf-8', errors='replace') for a in raw if a]
                if argv and Path(argv[0]).name == 'llama-server':
                    return {
                        flag: _cmdline_flag(argv, flag)
                        for flag in ('-ctk', '-ctv', '-b', '-ub', '--spec-type', '--spec-draft-n-max')
                    }
            except (OSError, ValueError):
                pass
    return {}


def stop_server(port: int) -> None:
    """Stop a running server on `port` if all slots are idle."""
    base_url = f'http://127.0.0.1:{port}'
    try:
        slots = http_json(f'{base_url}/slots', timeout=10)
        if any(s.get('is_processing') for s in slots):
            sys.exit('Server is currently processing a request. Wait for it to finish before stopping.')
    except urllib.error.HTTPError as exc:
        sys.exit(f'Server on port {port} returned HTTP {exc.code} on /slots (may still be loading); refusing to stop.')
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    pf = pid_file(port)
    if not pf.is_file():
        print(f'No PID file found at {pf}.')
        return
    try:
        pid = int(pf.read_text(encoding='utf-8').strip())
    except (OSError, ValueError):
        pf.unlink(missing_ok=True)
        runtime_meta_file(port).unlink(missing_ok=True)
        sys.exit(f'Removed corrupt PID file at {pf}.')

    is_server = _pid_is_llama_server(pid, port)
    if is_server is False:
        pf.unlink(missing_ok=True)
        runtime_meta_file(port).unlink(missing_ok=True)
        print(f'PID {pid} from {pf.name} is no longer a matching llama-server process; cleaned up stale PID file.')
        return

    try:
        if IS_WIN:
            subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], check=True, capture_output=True)
        else:
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if _pid_is_llama_server(pid, port) is False:
                    break
                time.sleep(0.2)
            else:
                os.kill(pid, signal.SIGKILL)
        print(f'Stopped server PID {pid} on port {port}.')
    except (ProcessLookupError, subprocess.CalledProcessError):
        print(f'Server PID {pid} is no longer running.')
    finally:
        pf.unlink(missing_ok=True)
        runtime_meta_file(port).unlink(missing_ok=True)


def _model_shard_fingerprint(model_path: Path) -> list[dict[str, int | str]]:
    entries: list[dict[str, int | str]] = []
    for shard in model_shards(model_path):
        st = shard.stat()
        entries.append({'name': shard.name, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns})
    return entries


def manage_slot(action: str, name: str, port: int) -> None:
    """Save or restore slot 0 on a running server."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        sys.exit('Slot name must match [A-Za-z0-9_-]+.')
    slot_dir = WORK_DIR / 'slot-cache'
    slot_dir.mkdir(parents=True, exist_ok=True)
    slot_file = f'{name}.bin'
    meta_file = slot_dir / f'{name}.json'
    base_url = f'http://127.0.0.1:{port}'

    try:
        slots = http_json(f'{base_url}/slots', timeout=20)
        if len(slots) != 1 or any(s.get('is_processing') for s in slots):
            sys.exit('Slot save/restore requires one idle slot.')
        props = http_json(f'{base_url}/props', timeout=20)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        sys.exit(f'Could not communicate with server on {base_url}: {exc}')

    raw_model = props.get('model_path')
    if not raw_model:
        sys.exit('Server /props did not report model_path.')
    model_path = Path(raw_model)
    if not model_path.is_absolute():
        model_path = (ROOT / model_path).resolve()
    if not model_path.is_file():
        sys.exit(f'Reported model file not found: {model_path}')

    stat = model_path.stat()
    flags = _read_running_server_flags(port)
    fingerprint = {
        'model_path': str(model_path),
        'model_bytes': stat.st_size,
        'model_mtime_ns': stat.st_mtime_ns,
        'shards': _model_shard_fingerprint(model_path),
        'build_info': props.get('build_info'),
        'n_ctx': props.get('default_generation_settings', {}).get('n_ctx'),
        'flags': flags,
    }
    if action == 'restore':
        if not meta_file.is_file():
            sys.exit(f'Snapshot metadata missing: {meta_file}')
        saved = json.loads(meta_file.read_text(encoding='utf-8-sig'))
        saved_fp = saved.get('fingerprint')
        if saved_fp is None and isinstance(saved.get('Fingerprint'), str):
            # Interop with legacy PowerShell Manage-LLMSlot.ps1 snapshots
            legacy = json.loads(saved['Fingerprint'])
            legacy_flags = {k: legacy.get(k) for k in ('-ctk', '-ctv', '-b', '-ub', '--spec-type', '--spec-draft-n-max')}
            if (
                legacy.get('ModelBytes') != stat.st_size
                or legacy.get('Build') != fingerprint['build_info']
                or legacy.get('Context') != fingerprint['n_ctx']
                or (flags and legacy_flags != flags)
            ):
                sys.exit('Model, build, context, or runtime flags differ from the saved slot.')
        else:
            if not isinstance(saved_fp, dict):
                sys.exit(f'Snapshot metadata format unrecognized: {meta_file}')
            # Compare shared keys; allow older llm.py snapshots lacking 'shards'/'flags' to still validate core fields
            for key in ('model_path', 'model_bytes', 'model_mtime_ns', 'build_info', 'n_ctx'):
                if saved_fp.get(key) != fingerprint.get(key):
                    sys.exit(f'Slot mismatch on {key}; start the matching model/build/context configuration.')
            for key in ('shards', 'flags'):
                if key in saved_fp and saved_fp[key] and fingerprint[key] and saved_fp[key] != fingerprint[key]:
                    sys.exit(f'Slot mismatch on {key} (e.g. --kv-cache or --draft-tokens); start the matching configuration.')

    t0 = time.monotonic()
    try:
        resp = http_json(
            f'{base_url}/slots/0?action={action}',
            method='POST',
            body={'filename': slot_file},
            timeout=600,
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        sys.exit(f'Slot {action} request failed: {exc}')
    elapsed = round(time.monotonic() - t0, 3)
    if action == 'save':
        meta_file.write_text(json.dumps({
            'fingerprint': fingerprint,
            'filename': slot_file,
            'server_response': resp,
        }, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'action': action, 'name': name, 'seconds': elapsed, 'file': str(slot_dir / slot_file)}, indent=2))


def _file_contains_bytes(path: Path, needle: bytes, chunk_size: int = 1 << 20) -> bool:
    overlap = max(0, len(needle) - 1)
    prev = b''
    try:
        with open(path, 'rb') as f:
            while chunk := f.read(chunk_size):
                if needle in (prev + chunk):
                    return True
                prev = chunk[-overlap:] if overlap else b''
    except OSError:
        return False
    return False


def backend_supports_draft_vocab(exe_dir: Path) -> bool:
    """True if this llama.cpp build knows --spec-draft-vocab (string lives in libllama-common)."""
    candidates = list(exe_dir.glob('libllama-common*')) + list(exe_dir.glob('llama-common*.dll')) + [exe_dir / SERVER_BIN]
    seen: set[Path] = set()
    for lib in candidates:
        try:
            real = lib.resolve()
        except OSError:
            continue
        if real in seen or not real.is_file():
            continue
        seen.add(real)
        if _file_contains_bytes(real, b'spec-draft-vocab'):
            return True
    return False


def draft_vocab_args(args: argparse.Namespace, exe_dir: Path, model_path: Path) -> list[str]:
    if args.draft_vocab is not None:
        if args.draft_vocab == '':
            return []
        vocab = Path(args.draft_vocab).expanduser().resolve()
        if not vocab.is_file():
            sys.exit(f'Draft vocabulary file not found: {vocab}')
    else:
        if not model_path.name.startswith(DRAFT_VOCAB_MODELS):
            return []
        if not DRAFT_VOCAB.is_file():
            return []
        vocab = DRAFT_VOCAB
    if not backend_supports_draft_vocab(exe_dir):
        print(f'Note: {exe_dir.name} has no --spec-draft-vocab; using the full draft vocabulary.')
        return []
    return ['--spec-draft-vocab', str(vocab)]


def _terminate_proc(proc: subprocess.Popen) -> int:
    if proc.poll() is not None:
        return proc.returncode
    try:
        proc.terminate()
        return proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()


def run_server(args: argparse.Namespace, model_path: Path | None) -> int:
    """Launch llama-server and tee output to log."""
    exe = resolve_server(args.backend_dir, args.backend)
    env = build_runtime_env(args.backend, exe.parent)
    device = args.device or ('Vulkan0' if args.backend == 'vulkan' else 'ROCm0')
    if args.backend == 'rocm':
        if args.kv_split:
            env['GGML_HIP_FA_KV_SPLIT'] = args.kv_split
        elif 'kv-split' in exe.parent.name and 'GGML_HIP_FA_KV_SPLIT' not in env:
            env['GGML_HIP_FA_KV_SPLIT'] = 'double'
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = WORK_DIR / 'logs'

    launch_meta: dict[str, object] | None = None
    if args.list_devices:
        default_log = f'{args.backend}-devices.log'
        log_path = Path(args.log_path).expanduser().resolve() if args.log_path else log_dir / default_log
        cmd = [str(exe), '-lv', '4', '--list-devices']
    else:
        if not model_path or not model_path.is_file():
            sys.exit(
                f'No model found at {model_path or MODELS_DIR}.\n'
                'Run `python llm.py --download-model`, or pass --model <path>.'
            )
        missing = missing_shards(model_path)
        if missing:
            names = ', '.join(p.name for p in missing)
            sys.exit(
                f'Model is missing required shard(s): {names}\n'
                'Run `python llm.py --download-model` to download/link all shards.'
            )
        if args.speculative == 'off' and args.spec_type and args.spec_type != 'none':
            sys.exit('Conflicting flags: --speculative off cannot be combined with --spec-type.')

        draft_threads = args.draft_threads or args.threads
        slot_dir = WORK_DIR / 'slot-cache'
        slot_dir.mkdir(parents=True, exist_ok=True)
        default_log = f'{args.backend}-server.log'
        log_path = Path(args.log_path).expanduser().resolve() if args.log_path else log_dir / default_log
        cmd = [
            str(exe),
            '-m', str(model_path), '--device', device,
            '--host', args.host, '--port', str(args.port),
            '-c', str(args.context), '-np', '1', '-ngl', '99', '-fa', 'on', '--jinja',
            '-ctk', args.kv_cache, '-ctv', args.kv_cache,
            '-b', str(args.batch_size), '-ub', str(args.micro_batch_size),
            '-t', str(args.threads), '-tb', str(args.batch_threads),
            '-td', str(draft_threads), '-tbd', str(args.batch_threads),
            '-lm', args.load_mode, '-lzm', args.lazy_mode,
            '-lv', str(args.log_verbosity),
            '--temp', str(args.temp), '--top-p', str(args.top_p),
            '--top-k', str(args.top_k), '--min-p', str(args.min_p),
            '--slot-save-path', str(slot_dir),
        ]
        if args.backend_sampling:
            cmd += ['--backend-sampling']
        if args.no_reasoning_preserve:
            cmd += ['--no-reasoning-preserve']
        head = resolve_mtp_head(args.mtp_head, model_path)
        if head and not head.is_file():
            sys.exit(f'MTP head not found: {head}')
        use_mtp = args.speculative == 'mtp' or (args.speculative == 'auto' and (
            'MTP' in model_path.name or head or (model_path.name == MODEL_NAME and MTP_BUILT_IN)
            or has_embedded_mtp(model_path)))
        active_spec_type: str | None = None
        active_draft_n: str | None = None
        if args.spec_type:
            if args.spec_type != 'none':
                active_spec_type = args.spec_type
                active_draft_n = str(args.draft_tokens)
                cmd += ['--spec-type', args.spec_type, '--spec-draft-n-max', active_draft_n]
                if args.draft_p_min > 0:
                    cmd += ['--spec-draft-p-min', str(args.draft_p_min)]
                if head and 'draft-mtp' in args.spec_type:
                    cmd += ['-md', str(head)]
                if 'draft-mtp' in args.spec_type:
                    cmd += draft_vocab_args(args, exe.parent, model_path)
        elif use_mtp:
            active_spec_type = 'draft-mtp'
            active_draft_n = str(args.draft_tokens)
            cmd += ['--spec-type', active_spec_type, '--spec-draft-n-max', active_draft_n]
            if args.draft_p_min > 0:
                cmd += ['--spec-draft-p-min', str(args.draft_p_min)]
            if head:
                cmd += ['-md', str(head)]
            cmd += draft_vocab_args(args, exe.parent, model_path)
        launch_meta = {
            'model_path': str(model_path),
            '-ctk': args.kv_cache,
            '-ctv': args.kv_cache,
            '-b': str(args.batch_size),
            '-ub': str(args.micro_batch_size),
            '--spec-type': active_spec_type,
            '--spec-draft-n-max': active_draft_n,
        }
        print(f'Starting {exe.name} ({args.backend}) on {device} (http://{args.host}:{args.port}). Log: {log_path}')

    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if not args.list_devices:
        pid_file(args.port).write_text(str(proc.pid), encoding='utf-8')
        if launch_meta is not None:
            launch_meta['pid'] = proc.pid
            runtime_meta_file(args.port).write_text(json.dumps(launch_meta, indent=2) + '\n', encoding='utf-8')

    prev_sigterm = None
    if not IS_WIN and hasattr(signal, 'SIGTERM'):
        def _handle_sigterm(_signum, _frame):
            raise KeyboardInterrupt
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        with open(log_path, 'w', encoding='utf-8', buffering=1) as log_f:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_f.write(line)
        return proc.wait()
    except KeyboardInterrupt:
        return _terminate_proc(proc)
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if proc.stdout is not None:
            proc.stdout.close()
        if not args.list_devices:
            pid_file(args.port).unlink(missing_ok=True)
            runtime_meta_file(args.port).unlink(missing_ok=True)


def _port_type(val: str) -> int:
    port = int(val)
    if not (1 <= port <= 65535):
        raise argparse.ArgumentTypeError('port must be between 1 and 65535')
    return port


def _prob_type(val: str) -> float:
    prob = float(val)
    if not (0.0 <= prob <= 1.0):
        raise argparse.ArgumentTypeError('probability must be between 0.0 and 1.0')
    return prob


def _positive_int(val: str) -> int:
    n = int(val)
    if n < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--download-model', action='store_true', help='download the recommended model into models/')
    ap.add_argument('--variant', help='model variant for --download-model (e.g. gsq-iq3_xxs, ud-q4_k_xl)')
    ap.add_argument('--update', action='store_true', help='install/update the llama.cpp backend')
    ap.add_argument('--build-optimal', action='store_true',
                    help='Linux: build + activate the patched llama.cpp Vulkan backend (outputs/build_optimal.py)')
    ap.add_argument('--jobs', type=_positive_int, help='parallel build jobs for --build-optimal')
    ap.add_argument('--no-activate', action='store_true', help='for --build-optimal: install without switching current backend')
    ap.add_argument('--backend', choices=['rocm', 'vulkan'], default=DEFAULT_BACKEND,
                    help='GPU backend (default: vulkan on Linux, rocm on Windows)')
    ap.add_argument('--tag', help='release tag for --update')
    ap.add_argument('--gfx', default='gfx1152', help='ROCm GPU target for --update (default: gfx1152)')
    ap.add_argument('--skip-test', action='store_true', help='skip smoke test during --update / --build-optimal')
    ap.add_argument('--stop', action='store_true', help='stop the server on --port when idle')
    ap.add_argument('--slot', choices=['save', 'restore'], help='save or restore slot 0')
    ap.add_argument('--name', default='pi-session', help='slot snapshot name (default: pi-session)')
    ap.add_argument('--list-devices', action='store_true', help='list detected GPU devices')
    ap.add_argument('--model', help='path to .gguf model file')
    ap.add_argument('--backend-dir', help='directory containing llama-server')
    ap.add_argument('--device', help='llama.cpp device (default: ROCm0 for rocm, Vulkan0 for vulkan)')
    ap.add_argument('--host', default='127.0.0.1', help='listen host (default: 127.0.0.1)')
    ap.add_argument('--port', type=_port_type, default=9931)
    ap.add_argument('--context', type=_positive_int, default=102400)
    ap.add_argument('--kv-cache', choices=['f16', 'q8_0'], default='f16')
    ap.add_argument('--kv-split', choices=['auto', 'double', 'half', 'quad'], help='override GGML_HIP_FA_KV_SPLIT (defaults to double for *-kv-split backends)')
    ap.add_argument('--load-mode', choices=['auto', 'none', 'mmap', 'mlock', 'mmap+mlock', 'dio'], default='auto')
    ap.add_argument('--lazy-mode', choices=['auto', 'on', 'off'], default='auto', help='on-demand disk reads for large tensors like PLE (default: auto)')
    ap.add_argument('--backend-sampling', action='store_true', help='enable GPU backend sampling (-bs)')
    ap.add_argument('--no-reasoning-preserve', action='store_true', help='do not preserve historical reasoning traces across turns')
    ap.add_argument('--mtp-head', help='separate MTP head .gguf (default: MTP_HEAD_NAME for the default model)')
    ap.add_argument('--speculative', choices=['auto', 'mtp', 'off'], default='auto')
    ap.add_argument('--spec-type', help='explicit --spec-type value (e.g. ngram-mod,draft-mtp)')
    ap.add_argument('--draft-tokens', type=int, choices=[1, 2, 3, 4, 5, 6], default=3)
    ap.add_argument('--draft-p-min', type=_prob_type, default=0.0, help='early-stop MTP drafting below this probability (default: 0.0)')
    ap.add_argument('--draft-vocab', help="trimmed MTP draft vocab JSON (default: DRAFT_VOCAB; '' = full vocab)")
    ap.add_argument('--batch-size', type=_positive_int, default=2048)
    ap.add_argument('--micro-batch-size', type=_positive_int, default=256)
    ap.add_argument('--threads', type=_positive_int, default=8)
    ap.add_argument('--batch-threads', type=_positive_int, default=8)
    ap.add_argument('--draft-threads', type=int, default=0)
    ap.add_argument('--temp', type=float, default=0.6, help='sampling temperature (default: 0.6)')
    ap.add_argument('--top-p', type=_prob_type, default=0.9, help='top-p sampling (default: 0.9)')
    ap.add_argument('--top-k', type=int, default=20, help='top-k sampling, 0 = disabled (default: 20)')
    ap.add_argument('--min-p', type=_prob_type, default=0.05, help='min-p sampling (default: 0.05)')
    ap.add_argument('--log-verbosity', type=int, default=3)
    ap.add_argument('--log-path', help='server log file path (default: work/logs/<backend>-server.log)')
    args = ap.parse_args()

    if args.download_model:
        cmd = [sys.executable, str(ROOT / 'outputs' / 'download_model.py')]
        if args.variant:
            cmd += ['--variant', args.variant]
        raise SystemExit(subprocess.call(cmd))

    if args.build_optimal:
        cmd = [sys.executable, str(ROOT / 'outputs' / 'build_optimal.py')]
        if args.jobs:
            cmd += ['--jobs', str(args.jobs)]
        if args.no_activate:
            cmd += ['--no-activate']
        if args.skip_test:
            cmd += ['--skip-test']
        if args.model:
            cmd += ['--model', str(Path(args.model).expanduser().resolve())]
        raise SystemExit(subprocess.call(cmd))

    if args.stop:
        stop_server(args.port)
        return

    if args.slot:
        manage_slot(args.slot, args.name, args.port)
        return

    model_path = resolve_model(args.model)
    if args.update:
        cmd = [sys.executable, str(ROOT / 'outputs' / 'update_backend.py'), '--backend', args.backend, '--gfx', args.gfx]
        if args.tag:
            cmd += ['--tag', args.tag]
        if model_path and model_path.is_file() and not missing_shards(model_path) and not args.skip_test:
            cmd += ['--model', str(model_path)]
            if head := resolve_mtp_head(args.mtp_head, model_path):
                cmd += ['--mtp-head', str(head)]
        else:
            cmd += ['--skip-test']
        raise SystemExit(subprocess.call(cmd))

    raise SystemExit(run_server(args, model_path))


if __name__ == '__main__':
    main()
