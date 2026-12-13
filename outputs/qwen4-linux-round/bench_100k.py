#!/usr/bin/env python3
"""102.4K populated-context benchmark for Qwen4-35B-A3B (Vulkan vs ROCm, MTP depths, -ub, KV quant)."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import llm  # noqa: E402
from bench_qwen4 import backend_dir, http_json, read_proc_stats, read_sensors  # noqa: E402

OUT_DIR = ROOT / 'outputs' / 'qwen4-linux-round'
WORK_OUT = ROOT / 'work' / 'qwen4-linux-round'
SLOT_DIR = WORK_OUT / 'slot-cache'
MODEL = ROOT / 'models' / llm.MODEL_NAME


def build_102k_prefix(n_blocks: int = 1200) -> str:
    # 1200 blocks * ~85.1 tok/block ~= 102,120 tokens
    parts = ['Here is a large Python codebase snapshot. Keep it in mind for upcoming questions.\n\n']
    for i in range(n_blocks):
        parts.append(
            f'def compute_metric_{i}(values: list[float], scale: float = {(i % 17) + 1}.{i % 9}) -> float:\n'
            f'    """Compute weighted window metric for pipeline stage {i} (bucket {i % 31})."""\n'
            f'    acc = 0.0\n'
            f'    for idx, val in enumerate(values):\n'
            f'        acc += (val * scale + {i % 13}) / (idx + 1)\n'
            f'    return acc\n\n'
        )
    return ''.join(parts)


def start_server(backend: str, tag: str, extra_args: list[str], port: int, log_name: str, context: int = 163840):
    bdir = backend_dir(backend, tag)
    exe = bdir / 'llama-server'
    env = llm.build_runtime_env(backend, bdir)
    device = 'Vulkan0' if backend == 'vulkan' else 'ROCm0'
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = WORK_OUT / f'{log_name}.log'
    cmd = [
        str(exe),
        '-m', str(MODEL), '--device', device,
        '-c', str(context), '-np', '1', '-ngl', '99', '-fa', 'on', '--jinja',
        '-b', '2048', '-t', '8', '-tb', '8', '-td', '8', '-tbd', '8',
        '--port', str(port), '-lm', 'auto', '-lzm', 'off', '-lv', '3',
        '--slot-save-path', str(SLOT_DIR),
        *extra_args,
    ]
    t0 = time.monotonic()
    log_f = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    deadline = time.time() + 240
    ready = False
    while time.time() < deadline and proc.poll() is None:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as r:
                if r.status == 200:
                    ready = True
                    break
        except OSError:
            pass
        time.sleep(1.0)
    load_s = round(time.monotonic() - t0, 2)
    if not ready:
        proc.terminate()
        log_f.close()
        tail = log_path.read_text(encoding='utf-8', errors='replace')[-1500:]
        raise RuntimeError(f'Server {log_name} failed to start ({load_s}s):\n{tail}')
    return proc, log_f, load_s


def stop_server(proc, log_f):
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    finally:
        log_f.close()


def send_req(port: int, name: str, messages: list[dict], temp: float, max_tokens: int, pid: int) -> dict:
    s_before = read_sensors()
    p_before = read_proc_stats(pid)
    t0 = time.monotonic()
    payload = {
        'model': 'local',
        'messages': messages,
        'temperature': temp,
        'seed': 42,
        'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if temp > 0:
        payload.update({'top_p': 0.95, 'top_k': 20})
    resp = http_json(f'http://127.0.0.1:{port}/v1/chat/completions', payload, timeout=2400)
    wall_s = round(time.monotonic() - t0, 3)
    s_after = read_sensors()
    p_after = read_proc_stats(pid)
    timings = resp.get('timings', {})
    msg = resp['choices'][0]['message']
    text = (msg.get('reasoning_content') or '') + '\n---\n' + (msg.get('content') or '')
    pp = timings.get('prompt_per_second', 0.0)
    tg = timings.get('predicted_per_second', 0.0)
    pn = timings.get('prompt_n', 0)
    cn = timings.get('cache_n', 0)
    gn = timings.get('predicted_n', 0)
    dn = timings.get('draft_n', 0)
    da = timings.get('draft_n_accepted', 0)
    acc = f'{da}/{dn} ({100*da/dn:.0f}%)' if dn else 'n/a'
    print(
        f'  [{name}] wall={wall_s:.2f}s cache={cn} prompt={pn} ({pp:.1f} t/s) | '
        f'gen={gn} ({tg:.2f} t/s) | draft={acc} | T={s_after.get("gpu_temp_c")}C P={s_after.get("gpu_power_w")}W',
        flush=True,
    )
    return {
        'name': name,
        'wall_s': wall_s,
        'timings': timings,
        'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
        'text_preview': text[:300],
        'sensors_before': s_before,
        'sensors_after': s_after,
        'proc_delta': {
            'majflt': p_after.get('majflt', 0) - p_before.get('majflt', 0),
            'vm_rss_mib': p_after.get('vm_rss_mib'),
        },
    }


def run_suite(mode: str, port: int = 9942):
    prefix = build_102k_prefix(1200)
    needle_q = (
        'In `compute_metric_42` and `compute_metric_777`, what are the exact default `scale` values and '
        'additive constants in the loop? Reply concisely first, then write a Python helper that runs both.'
    )
    cold_msgs = [{'role': 'user', 'content': prefix + needle_q}]
    followup_greedy = [
        {'role': 'user', 'content': prefix + needle_q},
        {'role': 'assistant', 'content': 'For `compute_metric_42`: scale=9.6, const=3. For `compute_metric_777`: scale=13.3, const=10.'},
        {'role': 'user', 'content': 'Write a clean Python dataclass `PipelineStage` and function `run_stages(values)` with type hints and 3 asserts. Output code only.'},
    ]
    followup_sampled = [
        {'role': 'user', 'content': prefix + needle_q},
        {'role': 'assistant', 'content': 'For `compute_metric_42`: scale=9.6, const=3. For `compute_metric_777`: scale=13.3, const=10.'},
        {'role': 'user', 'content': 'Implement a Python async batch runner that executes selected `compute_metric_*` stages concurrently with timeout and structured error reporting.'},
    ]

    if mode == 'vulkan':
        backend, kv, slot_name = 'vulkan', 'f16', 'vk-102k-f16.bin'
        init_args = ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']
        restored_cases = [
            ('vk-102k-mtp3-start', ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
            ('vk-102k-mtp2',       ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('vk-102k-mtp4',       ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '4']),
            ('vk-102k-mtp0',       ['-ctk', kv, '-ctv', kv, '-ub', '1024']),
            ('vk-102k-mtp3-ub512', ['-ctk', kv, '-ctv', kv, '-ub', '512',  '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
            ('vk-102k-mtp3-end',   ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
        ]
    elif mode == 'rocm':
        backend, kv, slot_name = 'rocm', 'f16', 'rocm-102k-f16.bin'
        init_args = ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']
        restored_cases = [
            ('rocm-102k-mtp3', ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
            ('rocm-102k-mtp2', ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
            ('rocm-102k-mtp0', ['-ctk', kv, '-ctv', kv, '-ub', '1024']),
        ]
    elif mode == 'vulkan-q8kv':
        backend, kv, slot_name = 'vulkan', 'q8_0', 'vk-102k-q8.bin'
        init_args = ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']
        restored_cases = [
            ('vk-102k-q8-mtp3', ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']),
            ('vk-102k-q8-mtp2', ['-ctk', kv, '-ctv', kv, '-ub', '1024', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']),
        ]
    else:
        raise ValueError(mode)

    out: dict = {'mode': mode, 'backend': backend, 'kv': kv, 'tag': 'b13171', 'cold': None, 'restored': []}

    # Step 1: cold 102K prefill + save slot
    print(f'\n=== [{mode}] Cold 102.4K prefill + slot save ===', flush=True)
    proc, log_f, load_s = start_server(backend, 'b13171', init_args, port, f'102k-{mode}-cold')
    try:
        cold_res = send_req(port, 'cold_102k_needle', cold_msgs, temp=0.0, max_tokens=192, pid=proc.pid)
        t_save = time.monotonic()
        save_resp = http_json(f'http://127.0.0.1:{port}/slots/0?action=save', {'filename': slot_name}, timeout=600)
        save_s = round(time.monotonic() - t_save, 3)
        slot_bytes = (SLOT_DIR / slot_name).stat().st_size if (SLOT_DIR / slot_name).is_file() else 0
        print(f'  [slot save] {slot_name} ({slot_bytes/1e9:.3f} GB) in {save_s}s', flush=True)
        out['cold'] = {
            'load_s': load_s, 'args': init_args, 'request': cold_res,
            'slot_save_s': save_s, 'slot_bytes': slot_bytes, 'save_resp': save_resp,
        }
    finally:
        stop_server(proc, log_f)

    # Step 2: restore slot in fresh servers for each config
    for label, cargs in restored_cases:
        print(f'\n=== [{mode}] Restored 102.4K: {label} ===', flush=True)
        proc, log_f, load_s = start_server(backend, 'b13171', cargs, port, f'102k-{label}')
        try:
            t_rest = time.monotonic()
            rest_resp = http_json(f'http://127.0.0.1:{port}/slots/0?action=restore', {'filename': slot_name}, timeout=600)
            rest_s = round(time.monotonic() - t_rest, 3)
            print(f'  [slot restore] {slot_name} in {rest_s}s', flush=True)
            r_greedy = send_req(port, 'followup_greedy', followup_greedy, temp=0.0, max_tokens=192, pid=proc.pid)
            # Re-restore slot before sampled so both start from identical 102K KV state!
            http_json(f'http://127.0.0.1:{port}/slots/0?action=restore', {'filename': slot_name}, timeout=600)
            r_sampled = send_req(port, 'followup_sampled', followup_sampled, temp=0.6, max_tokens=256, pid=proc.pid)
            out['restored'].append({
                'label': label, 'args': cargs, 'load_s': load_s,
                'slot_restore_s': rest_s, 'restore_resp': rest_resp,
                'greedy': r_greedy, 'sampled': r_sampled,
            })
        except Exception as e:
            print(f'  ERROR in {label}: {e}', flush=True)
            out['restored'].append({'label': label, 'args': cargs, 'error': str(e)})
        finally:
            stop_server(proc, log_f)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f'deep-102k-{mode}.json'
    dest.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(f'\nSaved {dest}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['vulkan', 'rocm', 'vulkan-q8kv'])
    ap.add_argument('--port', type=int, default=9942)
    args = ap.parse_args()
    run_suite(args.mode, args.port)


if __name__ == '__main__':
    main()
