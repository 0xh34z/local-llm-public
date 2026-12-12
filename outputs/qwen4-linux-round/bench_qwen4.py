#!/usr/bin/env python3
"""Controlled benchmark runner for Qwen4-35B-A3B on NixOS (ROCm vs Vulkan + flags).

Phases:
  bench            llama-bench sweep: b13115 ROCm vs b13171 ROCm vs b13171 Vulkan across depths + lzm/kv/ub
  server-backends  bracketed server A/B (Vulkan vs ROCm), greedy output sanity check, RSS/faults
  server-flags     server A/B on winning backend: lazy-mode, MTP 0..4, ngram+MTP, -bs, kv-cache, -ub
  deep-ctx         deep-context server test (32K & 64K+) comparing ROCm vs Vulkan + MTP depths
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import llm  # noqa: E402

OUT_DIR = ROOT / 'outputs' / 'qwen4-linux-round'
WORK_OUT = ROOT / 'work' / 'qwen4-linux-round'
MODEL = ROOT / 'models' / llm.MODEL_NAME


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding='utf-8').strip()
    except OSError:
        return None


def read_sensors() -> dict:
    info: dict = {'ts': round(time.time(), 2)}
    ac = read_text(Path('/sys/class/power_supply/ACAD/online'))
    if ac is not None:
        info['ac_online'] = ac == '1'
    bat_cap = read_text(Path('/sys/class/power_supply/BAT1/capacity'))
    bat_st = read_text(Path('/sys/class/power_supply/BAT1/status'))
    if bat_cap is not None:
        info['battery_pct'] = int(bat_cap)
    if bat_st is not None:
        info['battery_status'] = bat_st

    for hw in sorted(Path('/sys/class/drm/card1/device/hwmon').glob('hwmon*')):
        t = read_text(hw / 'temp1_input')
        p = read_text(hw / 'power1_average')
        if t is not None:
            info['gpu_temp_c'] = round(int(t) / 1000.0, 1)
        if p is not None:
            info['gpu_power_w'] = round(int(p) / 1e6, 2)
        break

    for clk in ('sclk', 'mclk', 'fclk'):
        txt = read_text(Path(f'/sys/class/drm/card1/device/pp_dpm_{clk}'))
        if txt:
            for line in txt.splitlines():
                if '*' in line:
                    info[f'gpu_{clk}'] = line.strip()
                    break

    meminfo = read_text(Path('/proc/meminfo'))
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith('MemAvailable:'):
                info['mem_avail_mib'] = int(line.split()[1]) // 1024
                break
    return info


def read_proc_stats(pid: int) -> dict:
    out: dict = {}
    status = read_text(Path(f'/proc/{pid}/status'))
    if status:
        for line in status.splitlines():
            if line.startswith('VmRSS:'):
                out['vm_rss_mib'] = int(line.split()[1]) // 1024
            elif line.startswith('VmSwap:'):
                out['vm_swap_mib'] = int(line.split()[1]) // 1024
    stat = read_text(Path(f'/proc/{pid}/stat'))
    if stat:
        # fields after ') ': minflt is index 7, majflt is index 9 (0-based after comm)
        after = stat.rsplit(')', 1)[-1].split()
        if len(after) > 10:
            out['minflt'] = int(after[7])
            out['majflt'] = int(after[9])
    return out


def backend_dir(backend: str, tag: str | None = None) -> Path:
    if tag:
        for p in sorted((ROOT / 'work' / 'backends').glob(f'llama-{tag}-bin-ubuntu-{backend}*')):
            srv = next(p.rglob('llama-server'), None)
            if srv:
                return srv.parent
        raise FileNotFoundError(f'Backend {backend} tag {tag} not found under work/backends')
    return llm.resolve_server(None, backend).parent


def run_llama_bench(label: str, backend: str, tag: str, extra_args: list[str]) -> dict:
    bdir = backend_dir(backend, tag)
    exe = bdir / 'llama-bench'
    env = llm.build_runtime_env(backend)
    device = 'Vulkan0' if backend == 'vulkan' else 'ROCm0'
    cmd = [
        str(exe),
        '-m', str(MODEL),
        '-dev', device,
        '-ngl', '99',
        '-fa', '1',
        '-t', '8',
        '-b', '2048',
        '-o', 'json',
        *extra_args,
    ]
    print(f'\n>>> [bench] {label}: {" ".join(cmd)}', flush=True)
    before = read_sensors()
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = round(time.monotonic() - t0, 2)
    after = read_sensors()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    (WORK_OUT / f'bench-{label}.stderr.log').write_text(res.stderr, encoding='utf-8')
    if res.returncode != 0:
        print(f'ERROR ({res.returncode}):\n{res.stderr[-1000:]}', flush=True)
        return {
            'label': label, 'backend': backend, 'tag': tag, 'cmd': cmd,
            'returncode': res.returncode, 'elapsed_s': elapsed,
            'sensors_before': before, 'sensors_after': after,
            'stderr_tail': res.stderr[-1500:],
        }
    rows = json.loads(res.stdout)
    summary = []
    for r in rows:
        summary.append({
            'n_prompt': r.get('n_prompt'),
            'n_gen': r.get('n_gen'),
            'n_depth': r.get('n_depth'),
            'n_ubatch': r.get('n_ubatch'),
            'type_k': r.get('type_k'),
            'type_v': r.get('type_v'),
            'avg_ts': round(r.get('avg_ts', 0.0), 3),
            'stddev_ts': round(r.get('stddev_ts', 0.0), 3),
            'avg_ns': r.get('avg_ns'),
            'samples_ts': [round(x, 3) for x in r.get('samples_ts', [])],
        })
        print(
            f"  d={r.get('n_depth'):6d} p={r.get('n_prompt'):4d} n={r.get('n_gen'):3d} "
            f"ub={r.get('n_ubatch'):4d} kv={r.get('type_k')}/{r.get('type_v')} -> "
            f"{r.get('avg_ts', 0):.2f} +/- {r.get('stddev_ts', 0):.2f} t/s",
            flush=True,
        )
    return {
        'label': label, 'backend': backend, 'tag': tag, 'cmd': cmd,
        'returncode': 0, 'elapsed_s': elapsed,
        'sensors_before': before, 'sensors_after': after,
        'rows': summary,
    }


def http_json(url: str, body: dict | None = None, timeout: int = 900) -> dict:
    data = json.dumps(body).encode('utf-8') if body is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method='POST' if data is not None else 'GET')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def run_server_case(
    label: str,
    backend: str,
    tag: str,
    server_args: list[str],
    requests_spec: list[dict],
    port: int = 9941,
    context: int = 163840,
) -> dict:
    bdir = backend_dir(backend, tag)
    exe = bdir / 'llama-server'
    env = llm.build_runtime_env(backend)
    device = 'Vulkan0' if backend == 'vulkan' else 'ROCm0'
    slot_dir = WORK_OUT / 'slot-cache'
    slot_dir.mkdir(parents=True, exist_ok=True)
    log_path = WORK_OUT / f'server-{label}.log'
    cmd = [
        str(exe),
        '-m', str(MODEL), '--device', device,
        '-c', str(context), '-np', '1', '-ngl', '99', '-fa', 'on', '--jinja',
        '-b', '2048', '-t', '8', '-tb', '8', '-td', '8', '-tbd', '8',
        '--port', str(port), '-lv', '3',
        '--slot-save-path', str(slot_dir),
        *server_args,
    ]
    print(f'\n>>> [server] {label}: backend={backend} tag={tag} extra={" ".join(server_args)}', flush=True)
    before = read_sensors()
    t_start = time.monotonic()
    with open(log_path, 'w', encoding='utf-8') as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            ready = False
            deadline = time.time() + 240
            while time.time() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as r:
                        if r.status == 200:
                            ready = True
                            break
                except OSError:
                    pass
                time.sleep(1.0)
            load_s = round(time.monotonic() - t_start, 2)
            if not ready:
                tail = log_path.read_text(encoding='utf-8', errors='replace')[-1500:]
                print(f'  FAILED to start ({load_s}s):\n{tail}', flush=True)
                return {'label': label, 'ok': False, 'load_s': load_s, 'log_tail': tail}

            proc_after_load = read_proc_stats(proc.pid)
            results = []
            for spec in requests_spec:
                p_before = read_proc_stats(proc.pid)
                s_before = read_sensors()
                t0 = time.monotonic()
                endpoint = spec.get('endpoint', '/v1/chat/completions')
                resp = http_json(f'http://127.0.0.1:{port}{endpoint}', spec['payload'], timeout=1200)
                wall_s = round(time.monotonic() - t0, 3)
                s_after = read_sensors()
                p_after = read_proc_stats(proc.pid)

                timings = resp.get('timings', {})
                text = ''
                if 'choices' in resp and resp['choices']:
                    msg = resp['choices'][0].get('message', {})
                    text = (msg.get('reasoning_content') or '') + '\n---\n' + (msg.get('content') or '')
                elif 'content' in resp:
                    text = resp.get('content', '')
                row = {
                    'name': spec['name'],
                    'wall_s': wall_s,
                    'timings': timings,
                    'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()[:16],
                    'text_preview': text[:200],
                    'sensors_before': s_before,
                    'sensors_after': s_after,
                    'proc_delta': {
                        'minflt': p_after.get('minflt', 0) - p_before.get('minflt', 0),
                        'majflt': p_after.get('majflt', 0) - p_before.get('majflt', 0),
                        'vm_rss_mib': p_after.get('vm_rss_mib'),
                    },
                }
                results.append(row)
                pp = timings.get('prompt_per_second', 0.0)
                tg = timings.get('predicted_per_second', 0.0)
                pn = timings.get('prompt_n', 0)
                cn = timings.get('cache_n', 0)
                gn = timings.get('predicted_n', 0)
                dn = timings.get('draft_n', 0)
                da = timings.get('draft_n_accepted', 0)
                acc = f'{da}/{dn} ({100*da/dn:.0f}%)' if dn else 'n/a'
                print(
                    f"  [{spec['name']}] cache={cn} prompt={pn} ({pp:.1f} t/s) | "
                    f"gen={gn} ({tg:.2f} t/s) | draft={acc} | majflt={row['proc_delta']['majflt']} "
                    f"rss={row['proc_delta']['vm_rss_mib']}MiB | T={s_after.get('gpu_temp_c')}C P={s_after.get('gpu_power_w')}W",
                    flush=True,
                )
            return {
                'label': label, 'ok': True, 'backend': backend, 'tag': tag,
                'server_args': server_args, 'load_s': load_s,
                'sensors_start': before, 'proc_after_load': proc_after_load,
                'requests': results,
            }
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def build_standard_requests() -> list[dict]:
    repo_code = (ROOT / 'llm.py').read_text(encoding='utf-8')
    return [
        {
            'name': 'warmup',
            'payload': {
                'model': 'local',
                'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
                'temperature': 0.0, 'seed': 42, 'max_tokens': 24,
                'chat_template_kwargs': {'enable_thinking': False},
            },
        },
        {
            'name': 'greedy_sanity',
            'payload': {
                'model': 'local',
                'messages': [{'role': 'user', 'content': 'Write a clean Python function `merge_intervals(intervals)` with type hints and 3 short assert tests. Output code only.'}],
                'temperature': 0.0, 'seed': 42, 'max_tokens': 192,
                'chat_template_kwargs': {'enable_thinking': False},
            },
        },
        {
            'name': 'code_novel',
            'payload': {
                'model': 'local',
                'messages': [{'role': 'user', 'content': 'Implement a production-grade async token-bucket rate limiter in Python 3.12 with per-key limits, burst support, wait/try_acquire methods, and pytest unit tests.'}],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 42, 'max_tokens': 320,
                'chat_template_kwargs': {'enable_thinking': False},
            },
        },
        {
            'name': 'code_edit_reuse',
            'payload': {
                'model': 'local',
                'messages': [{'role': 'user', 'content': (
                    'Here is our current `llm.py`:\n```python\n' + repo_code + '\n```\n'
                    'Rewrite `resolve_server`, `build_runtime_env`, and `manage_slot` cleanly with an added `health_check(port)` helper, keeping existing comments and structure intact.'
                )}],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 42, 'max_tokens': 320,
                'chat_template_kwargs': {'enable_thinking': False},
            },
        },
    ]


def build_long_prompt(target_words: int) -> str:
    # Deterministic unique Python modules to avoid artificial compression while representing code context
    parts = ['Here is a large Python codebase snapshot. Answer the final question concisely.\n']
    i = 0
    words = 12
    while words < target_words:
        block = (
            f'def compute_metric_{i}(values: list[float], scale: float = {(i % 17) + 1}.{i % 9}) -> float:\n'
            f'    """Compute weighted window metric for pipeline stage {i} (bucket {i % 31})."""\n'
            f'    acc = 0.0\n'
            f'    for idx, val in enumerate(values):\n'
            f'        acc += (val * scale + {i % 13}) / (idx + 1)\n'
            f'    return acc\n\n'
        )
        parts.append(block)
        words += 38
        i += 1
    parts.append(
        'Question: In `compute_metric_42`, what is the default `scale` parameter and the additive constant in the loop? '
        'Then write a concise Python wrapper that benchmarks `compute_metric_42` and `compute_metric_43`.'
    )
    return ''.join(parts)


def save_json(name: str, data: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f'\nSaved {p}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['bench', 'server-backends', 'server-flags', 'deep-ctx'])
    ap.add_argument('--winner', choices=['vulkan', 'rocm'], default='vulkan')
    ap.add_argument('--depths', default='0,8192,32768')
    ap.add_argument('--deep-words', type=int, default=20000)
    args = ap.parse_args()

    if args.phase == 'bench':
        depths = args.depths
        results = {'phase': 'bench', 'model': MODEL.name, 'runs': []}
        # 1. b13115 ROCm baseline (d=0, 8192)
        results['runs'].append(run_llama_bench(
            'rocm-b13115', 'rocm', 'b13115',
            ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lzm', 'auto', '-r', '3', '-d', '0,8192', '-p', '3,512', '-n', '32'],
        ))
        # 2. b13171 ROCm across depths
        results['runs'].append(run_llama_bench(
            'rocm-b13171', 'rocm', 'b13171',
            ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lzm', 'auto', '-r', '3', '-d', depths, '-p', '3,4,512', '-n', '32'],
        ))
        # 3. b13171 Vulkan across depths
        results['runs'].append(run_llama_bench(
            'vulkan-b13171', 'vulkan', 'b13171',
            ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lzm', 'auto', '-r', '3', '-d', depths, '-p', '3,4,512', '-n', '32'],
        ))
        # 4. Bracket check: b13171 ROCm d=0,8192 again to catch thermal drift
        results['runs'].append(run_llama_bench(
            'rocm-b13171-bracket', 'rocm', 'b13171',
            ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lzm', 'auto', '-r', '3', '-d', '0,8192', '-p', '3,512', '-n', '32'],
        ))
        save_json('bench-results.json', results)

    elif args.phase == 'server-backends':
        reqs = build_standard_requests()
        base_flags = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lm', 'auto', '-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']
        results = {'phase': 'server-backends', 'runs': []}
        for lbl, be in [('vk-1', 'vulkan'), ('rocm-1', 'rocm'), ('vk-2', 'vulkan')]:
            results['runs'].append(run_server_case(lbl, be, 'b13171', base_flags, reqs))
        save_json('server-backends.json', results)

    elif args.phase == 'server-flags':
        reqs = build_standard_requests()
        be = args.winner
        base = ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lm', 'auto']
        cases = [
            ('lzm-auto-mtp2', base + ['-lzm', 'auto', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('lzm-off-mtp2',  base + ['-lzm', 'off',  '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('lzm-off-mtp0',  base + ['-lzm', 'off']),
            ('lzm-off-mtp1',  base + ['-lzm', 'off',  '--spec-type', 'draft-mtp', '--spec-draft-n-max', '1']),
            ('lzm-off-mtp3',  base + ['-lzm', 'off',  '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
            ('lzm-off-mtp4',  base + ['-lzm', 'off',  '--spec-type', 'draft-mtp', '--spec-draft-n-max', '4']),
            ('lzm-off-ngram-mod-mtp2',   base + ['-lzm', 'off', '--spec-type', 'ngram-mod,draft-mtp', '--spec-draft-n-max', '2']),
            ('lzm-off-ngram-mod-mtp3',   base + ['-lzm', 'off', '--spec-type', 'ngram-mod,draft-mtp', '--spec-draft-n-max', '3']),
            ('lzm-off-ngram-cache-mtp2', base + ['-lzm', 'off', '--spec-type', 'ngram-cache,draft-mtp', '--spec-draft-n-max', '2']),
            ('lzm-off-mtp2-bs',          base + ['-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '--backend-sampling']),
            ('lzm-off-mtp2-ub1024',      ['-ctk', 'f16', '-ctv', 'f16', '-ub', '1024', '-lm', 'auto', '-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('lzm-off-mtp2-q8kv',        ['-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '512', '-lm', 'auto', '-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('lzm-off-mtp2-ctrl-end',    base + ['-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
        ]
        results = {'phase': 'server-flags', 'backend': be, 'runs': []}
        for lbl, flags in cases:
            results['runs'].append(run_server_case(lbl, be, 'b13171', flags, reqs))
        save_json('server-flags.json', results)

    elif args.phase == 'deep-ctx':
        prompt = build_long_prompt(args.deep_words)
        reqs = [
            {
                'name': 'cold_long_prompt',
                'payload': {
                    'model': 'local',
                    'messages': [{'role': 'user', 'content': prompt}],
                    'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 42, 'max_tokens': 256,
                    'chat_template_kwargs': {'enable_thinking': False},
                },
            },
            {
                'name': 'cached_followup',
                'payload': {
                    'model': 'local',
                    'messages': [
                        {'role': 'user', 'content': prompt},
                        {'role': 'assistant', 'content': 'In `compute_metric_42`, `scale` defaults to `9.6` and the additive constant is `3`.'},
                        {'role': 'user', 'content': 'Now also add error handling for empty lists and write 4 unit tests using unittest.'},
                    ],
                    'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 42, 'max_tokens': 256,
                    'chat_template_kwargs': {'enable_thinking': False},
                },
            },
        ]
        results = {'phase': 'deep-ctx', 'deep_words': args.deep_words, 'runs': []}
        for lbl, be, extra in [
            ('vulkan-mtp2-f16', 'vulkan', ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lm', 'auto', '-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('vulkan-mtp3-f16', 'vulkan', ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lm', 'auto', '-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
            ('rocm-mtp2-f16',   'rocm',   ['-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-lm', 'auto', '-lzm', 'off', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
        ]:
            results['runs'].append(run_server_case(lbl, be, 'b13171', extra, reqs))
        save_json('deep-ctx.json', results)


if __name__ == '__main__':
    main()
