# Artifact index

This page separates active tooling and public benchmark evidence from files the
reports refer to that do not ship. It is checked by `outputs/check_links.py`
together with `README.md`, `BUILD.md`, and `AGENTS.md`.

## Start here (active tooling & checks)

- [README](../README.md) - headline results, quick starts, methodology and caveats.
- [BUILD.md](../BUILD.md) - Linux optimal Vulkan build, Windows ROCm setup and historical Qwen3.6 patched DLL build.
- [AGENTS.md](../AGENTS.md) - concise setup guide for coding agents.
- [llm.py](../llm.py) / [llm.ps1](../llm.ps1) - cross-platform and Windows PowerShell launchers.
- [llm_common.py](llm_common.py) - shared GGUF KV metadata parser, sharded-model helpers, and runtime environment setup.
- [download_model.py](download_model.py) - resumable, size/SHA-256-verified Hugging Face GGUF downloader.
- [update_backend.py](update_backend.py) - official llama.cpp release updater with safe archive extraction and smoke test.
- [build_optimal.py](build_optimal.py) - reproducible Linux patched Vulkan build (`llama.cpp` pinned commit + Qwen4 patches).
- [vocab/qwen4-en-code-nl48.json](../vocab/qwen4-en-code-nl48.json) - trimmed 48K MTP draft vocabulary for `Qwen4-*`.
- [Start-ROCmServer.ps1](Start-ROCmServer.ps1) / [Stop-ROCmServer.ps1](Stop-ROCmServer.ps1) / [Manage-LLMSlot.ps1](Manage-LLMSlot.ps1) - Windows ROCm server & slot helpers.
- [check_repo.py](check_repo.py) / [Check-Repo.ps1](Check-Repo.ps1) - run every local check in one command (cross-platform / Windows).
- [check_json.py](check_json.py) - validates strict UTF-8 JSON across `outputs/` and `vocab/`.
- [check_hashes.py](check_hashes.py) - validates published SHA-256 values.
- [check_links.py](check_links.py) - validates Markdown links; `--all` audits reports too.
- [private-links.txt](private-links.txt) - known-private link targets skipped by `--all`.
- [test_core.py](test_core.py) - stdlib unit tests for core scripts, GGUF MTP detection, and archive/download safety.
- [test_byte_budget.py](test_byte_budget.py) - synthetic-GGUF unit tests for [byte_budget.py](byte_budget.py).
- [requirements.txt](requirements.txt) - Python dependencies for `byte_budget.py` and its tests.
- [run_benchmarks.ps1](run_benchmarks.ps1) / [run_depth_bench.ps1](run_depth_bench.ps1) - benchmark suites.

## Main reports

| Report | What it covers |
|---|---|
| [Qwen4 Linux round](qwen4-linux-round/REPORT.md) | Qwen4-35B-A3B on Linux Vulkan vs ROCm, GSQ-RCO IQ3_XXS, patched Vulkan shaders, draft vocab, adaptive MTP |
| [Ceiling round](ceiling-round/REPORT.md) | Measured decode vs GGUF byte floors |
| [Stream bandwidth](stream-bandwidth-gfx1152/REPORT.md) | Sustained memory read bandwidth on gfx1152 |
| [Vulkan round](vulkan-round/REPORT.md) | HIP vs Vulkan across context depths (Qwen3.6) |
| [MMVQ round](mmvq-round/REPORT.md) | Matrix-vector launch shape experiments |
| [Attention workgroup round](attention-workgroup-round/REPORT.md) | 128 threads and Q-in-LDS experiments |
| [Laptop hardware round](laptop-hardware-round/REPORT.md) | AC mode, block counts, cold microbatch |
| [Cold microbatch A/B](cold-microbatch-abba-100k/REPORT.md) | Microbatch 512 vs 1024 on a cold prompt |
| [Tuning round 3](Tuning-round-3-results.md) | KV split follow-ups, 128K and 160K |
| [KV split](kv-split-100k-results-verified/REPORT.md) | The 8-block experiment |
| [MMA tile](mma-tile-100k-results-verified/REPORT.md) | Tile column width comparison |
| [Attention dispatch](attention-dispatch-100k-results/REPORT.md) | Forced tile vs vector vs automatic |
| [Thread sweep](thread-sweep-100k-results/REPORT.md) | Generation thread count |
| [HIP op profile](hip-op-profile-results/REPORT.md) | Diagnostic backend timings (provisional) |
| [Cold prefill and reuse](Cold-prefill-and-reuse.md) | Slot save and restore workflow |
| [ROCm tuning results](ROCm-tuning-results.md) | MTP depth and K/V precision |

## Public supporting data

Each report directory contains the summaries, manifests and sample tables needed
to read its claims. All tracked JSON files are strict UTF-8 without BOM, verified
by `check_json.py`.

The raw file is not always included. Comparisons, request/response dumps,
generated text and server logs are omitted for size and privacy. Some report
links therefore point at files that are not present. Those exact targets are
listed in [private-links.txt](private-links.txt); `python outputs/check_links.py --all`
skips them and CI runs that full audit. This is expected and is documented at the
top of the README.

## Intentionally private or local

These live under `models/`, `work/` or in per-machine directories and are never committed:

- ROCm runtime and build tool virtual environments.
- Official and locally built backend binaries (`work/backends/`, `work/hip-kv-split-bin/`).
- Model GGUF weights (~27 GB for default Qwen4 GSQ-RCO IQ3_XXS; ~36 GB for UD-Q4_K_XL; ~21 GB for legacy Qwen3.6).
- Saved session slots, including the 103K and 160K prefixes used by cached tests.
- ADLX telemetry CSVs, build logs, server logs (`work/logs/`) and full request dumps.
- Pi agent state under `~/.pi/agent`, optionally used by the websearch loader integration test.

## Local checks

Run everything with one command:

```bash
python3 outputs/check_repo.py        # Linux / macOS / Windows
```

```powershell
.\outputs\Check-Repo.ps1             # Windows (includes full PS parse + npm ci + byte_budget)
```

Individual checks are also available:

```bash
python -m py_compile llm.py
python -m compileall -q outputs
python outputs/check_json.py
python outputs/check_hashes.py
python outputs/check_links.py --all
python outputs/test_core.py
python outputs/test_byte_budget.py   # requires outputs/requirements.txt
node --test outputs/pi-extensions/performance/performance.test.mjs
node --test outputs/pi-extensions/websearch/websearch.test.mjs
```

The websearch unit tests use `@sinclair/typebox` from their own `package.json`.
The one integration test that loads an installed Pi agent skips automatically when
Pi is not present.

PowerShell scripts can be parsed without running them:

```powershell
$tokens = $null; $errors = $null
[System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path 'outputs\run_benchmarks.ps1'), [ref]$tokens, [ref]$errors) | Out-Null
$errors
```
