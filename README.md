# Local LLM on integrated graphics

Notes, scripts and benchmark evidence from tuning Qwen3.6-35B-A3B (a MoE model with a native MTP draft head) on a Framework Laptop 13: Ryzen AI 7 350, Radeon 860M (gfx1152), 64 GB DDR5-5600, Windows 11. The goal is a usable local coding agent at 100K+ populated context, with a practical target of 15 generation tokens/s.

Blog post on [kaspervandekimmenade.nl](https://kaspervandekimmenade.nl/)

This is a personal research repo, not a polished project. Numbers are measurements from one machine. Where something is a calculation or a hypothesis, the report says so.

## Linux quick start (Qwen4-35B-A3B, Vulkan)

```bash
python3 llm.py --download-model   # model into models/
python3 llm.py --build-optimal    # build patched llama.cpp Vulkan backend (~15 min; uses `nix shell` on NixOS)
python3 llm.py                    # start the server on http://127.0.0.1:9931
```

`--build-optimal` pins upstream llama.cpp, applies the patches in [outputs/qwen4-linux-round](outputs/qwen4-linux-round/REPORT.md)
(upstream Vulkan PRs, IQ2/IQ3 INT8 WMMA prefill & `dp4a` MMVQ shaders, `Q8_0`/RDNA 3.5 decode tuning, and adaptive MTP draft length), builds, smoke-tests and activates it. Together with the
trimmed draft vocabulary in `vocab/`, Round 4 adds another +11–18% prefill (`pp512` up to ~350–367 t/s) and +4–6% MTP-3 decode (`47.1 t/s` greedy, `28.7–29.4 t/s` Dutch) on top of Round 2/3's +14–20% gains.
`python3 llm.py --update` installs a stock release instead (works, but slower).

## Headline results

| Measurement | Result |
|---|---|
| Baseline | ROCm (HIP), F16 K/V, MTP 2, context 163840, one slot, batch 2048, microbatch 512, 8 threads |
| Generation at ~103K populated context | about 17 tokens/s sampled; 16.70 with the 8-block KV split vs 14.72 for bracketed controls on the original synthetic benchmark |
| Generation at ~160K populated context | about 15 tokens/s sampled, not a guaranteed floor |
| Restored 103K session, short follow-up | 53 new tokens evaluated, first output in about 1 s |
| Fully uncached 102400-token prompt | about 11 to 12 minutes to first output, which is why slot caching matters |
| Measured memory read bandwidth | 81.98 GB/s (theoretical 89.6 GB/s) |

MTP 2 runs at roughly 70 to 72 percent of its byte-bandwidth floor at 103K and 160K. See the ceiling report below for the breakdown.

## Key findings

- **Single-token attention is already at the memory floor** (0.26 µs vs 0.25 µs per populated token), so the remaining headroom is in 3-token verification and the MTP draft passes. See [ceiling round](outputs/ceiling-round/REPORT.md).
- **MTP 2 beats MTP 1 and MTP 3** on sampled code output at 103K and 160K. See [ROCm tuning results](outputs/ROCm-tuning-results.md) and the ceiling round.
- **Eight stream-K blocks instead of four** for the Q3/D256/F16 attention shape at 100K+ tokens gave about +13% on the original benchmark. Six, ten and twelve blocks lost. The change is [outputs/hip-kv-split-build/experiment.patch](outputs/hip-kv-split-build/experiment.patch); see [KV split results](outputs/kv-split-100k-results-verified/REPORT.md) and [Tuning round 3](outputs/Tuning-round-3-results.md).
- **HIP beats Vulkan at long context on Qwen3.6** (17.36 vs 12.37 tokens/s at 103K) even though Vulkan is faster at short context. See [Vulkan round](outputs/vulkan-round/REPORT.md). On **Qwen4-35B-A3B**, this reverses: Vulkan enables sparse Flash Attention on RDNA 3.5 where HIP falls back to dense attention, making Vulkan the Linux default (29.24 vs 18.91 tokens/s at 105K; see [Qwen4 Linux round](outputs/qwen4-linux-round/REPORT.md)).
- **Several ideas were tested and rejected**: forced tile or vector attention, other MMA tile widths, 128-thread workgroups, Q in LDS, MMVQ launch shapes, thread sweeps. They are documented so nobody repeats them. See the [attention workgroup round](outputs/attention-workgroup-round/REPORT.md) and the [MMVQ round](outputs/mmvq-round/REPORT.md).
- **Per-op profilers on Windows lie.** `hipEventRecord` costs about 25 µs per event, which inflates small ops. See [HIP op profile](outputs/hip-op-profile-results/REPORT.md).
- **Slot caching makes it usable.** A saved 103K-token prefix restores in about 2 seconds. See [Cold prefill and reuse](outputs/Cold-prefill-and-reuse.md) and [Windows speed round](outputs/Windows-speed-round.md).

## Reports

| Report | What it covers |
|---|---|
| [Qwen4 Linux round](outputs/qwen4-linux-round/REPORT.md) | Qwen4-35B-A3B on Linux Vulkan vs ROCm, GSQ-RCO IQ3_XXS, patched Vulkan shaders, draft vocab, adaptive MTP |
| [Ceiling round](outputs/ceiling-round/REPORT.md) | Measured decode vs GGUF byte floors |
| [Stream bandwidth](outputs/stream-bandwidth-gfx1152/REPORT.md) | Sustained memory read bandwidth on gfx1152 |
| [Vulkan round](outputs/vulkan-round/REPORT.md) | HIP vs Vulkan across context depths |
| [MMVQ round](outputs/mmvq-round/REPORT.md) | Matrix-vector launch shape experiments |
| [Attention workgroup round](outputs/attention-workgroup-round/REPORT.md) | 128 threads and Q-in-LDS experiments |
| [Laptop hardware round](outputs/laptop-hardware-round/REPORT.md) | AC power mode, block counts, cold microbatch |
| [Cold microbatch A/B](outputs/cold-microbatch-abba-100k/REPORT.md) | Microbatch 512 vs 1024 on a cold 102400-token prompt |
| [Tuning round 3](outputs/Tuning-round-3-results.md) | KV split follow-ups, 128K and 160K, microbatch |
| [KV split](outputs/kv-split-100k-results-verified/REPORT.md) | The 8-block experiment |
| [MMA tile](outputs/mma-tile-100k-results-verified/REPORT.md) | Tile column width comparison |
| [Attention dispatch](outputs/attention-dispatch-100k-results/REPORT.md) | Forced tile vs forced vector vs automatic |
| [Thread sweep](outputs/thread-sweep-100k-results/REPORT.md) | Generation thread count |
| [HIP op profile](outputs/hip-op-profile-results/REPORT.md) | Diagnostic backend timings (provisional) |
| [Cold prefill and reuse](outputs/Cold-prefill-and-reuse.md) | Slot save and restore workflow |
| [ROCm tuning results](outputs/ROCm-tuning-results.md) | MTP depth and K/V precision |

Small summary files (summaries, samples, manifests, comparisons) are included next to the reports, with local paths replaced by placeholders such as `<repo>`, `<models>` and `%USERPROFILE%`. The full raw data is not public: request and response dumps, generated text, server and build logs, test fixtures and saved slots. Some report links therefore do not resolve, and those reports have a note at the top.

## Layout

- `llm.py` / `llm.ps1`: cross-platform (Linux & Windows) and Windows PowerShell entry points for downloading models, installing/building backends, running the server, and saving/restoring slots.
- `vocab/`: trimmed MTP draft vocabularies (e.g. `vocab/qwen4-en-code-nl48.json`).
- `outputs/`: runtime helper scripts (`llm_common.py`, `download_model.py`, `update_backend.py`, `build_optimal.py`, `Start-ROCmServer.ps1`, `Manage-LLMSlot.ps1`), repo checkers/tests (`check_repo.py`, `Check-Repo.ps1`, `test_core.py`), Pi extensions, patches, and benchmark reports. [INDEX.md](outputs/INDEX.md) maps active tooling, public evidence, and known-private data.
- `models/` and `work/`: not in this repo (gitignored). Downloaded GGUFs go in `models/`; runtimes, backends, logs (`work/logs/`), private builds, and slot caches go in `work/`.

Useful scripts: `outputs/check_repo.py` / `outputs/Check-Repo.ps1` (runs every local check), `outputs/test_core.py` (stdlib unit tests for core scripts), `outputs/Start-ROCmServer.ps1` (Windows ROCm launcher), `outputs/Manage-LLMSlot.ps1` (slot save and restore), `outputs/byte_budget.py` (GGUF byte floors; needs `outputs/requirements.txt` plus a llama.cpp checkout with `gguf-py`), `outputs/stream_bandwidth.hip` (bandwidth probe), `outputs/launch_overhead.hip` (dispatch and event overhead probe), `outputs/run_depth_bench.ps1` (depth benchmark, `-Runtime vulkan` for Vulkan), `outputs/run_benchmarks.ps1` (three-test summary).

## Building from source

Full build instructions are in [BUILD.md](BUILD.md). It covers:

1. Building the optimal Linux Vulkan backend (`python3 llm.py --build-optimal` / `outputs/build_optimal.py`)
2. Installing the Windows ROCm 10.0 runtime (pip wheels, no system install needed)
3. Downloading an official llama.cpp Windows ROCm release (or pinning b11888 for the historical Qwen3.6 reports)
4. Optional: applying the 8-block KV split patch and building replacement `ggml-hip.dll` (Qwen3.6 reports)
5. SHA-256 hashes for the official release DLLs and the patched HIP backend

## Windows quick start

Requirements: Windows 11, an AMD GPU supported by the ROCm 10.0 wheels (tested on a Radeon 860M, gfx1152), and Python 3.11+. (`python llm.py` also works on Windows.)

1. Get a model: `.\llm.ps1 -DownloadModel` downloads the current default (`Qwen4-35B-A3B GSQ-RCO IQ3_XXS`, ~27 GB across two shards: shard 1 from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), shard 2 from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) into `models\`. Or drop any `.gguf` there yourself and pass `-Model models\<file>.gguf` (or set `$ModelName` in `llm.ps1`). MTP speculative decoding is enabled automatically whenever the filename contains `MTP` or the GGUF metadata defines `*.nextn_predict_layers > 0`.
2. Install the backend:

   ```powershell
   .\llm.ps1 -Update
   ```

   This creates the isolated ROCm runtime in `work\rocm10-runtime` if it is missing, downloads the newest official llama.cpp Windows ROCm release into `work\backends\`, smoke-tests it with your model, and only then makes it the active backend. Re-run it any time to upgrade; old versions stay on disk. Use `-Tag b13171` to pin or roll back to a specific Qwen4-compatible release (`b12969+`; `b11888` is for the historical Qwen3.6 reports only).
3. Start the server:

   ```powershell
   .\llm.ps1
   ```

Using an AI agent? See [AGENTS.md](AGENTS.md).

The reproducible benchmark setup (Linux optimal Vulkan build + Windows pinned b11888 / optional patched DLL) is documented in [BUILD.md](BUILD.md).

With explicit options:

```powershell
.\outputs\Start-ROCmServer.ps1 -DraftTokens 3 -KvCache f16 -Threads 8 -BatchSize 2048 -MicroBatchSize 1024
```

The launcher and its stop script accept `-Port` (default 9931); the launchers also
accept `-ModelPath` and `-Context` if your setup differs from the defaults.

To reproduce the numbers in this repo, use the 8-block patched backend (`work/hip-kv-split-bin`). See BUILD.md step 3 for the patch and build steps.

## Quick benchmark

Run the standard three-test benchmark suite:

```powershell
.\outputs\run_benchmarks.ps1
.\outputs\run_benchmarks.ps1 -Runtime Vulkan
```

The script always runs test 1, the 103K populated decode measurement. Tests 2 and 3
are cached-prefix measurements and need a saved slot, because slots are large and
contain generated conversation state, so they are not in this repo:

```powershell
.\outputs\run_benchmarks.ps1 -Slot103k my-103k.bin -Slot160k my-160k.bin
```

Without those arguments the cached tests are recorded as skipped, not silently
substituted with another run. Use `-Port`, `-Context` and `-ModelPath` if your
server port, allocation or model location differs from the defaults.

Expect roughly 15-17 tok/s for test 1 at 103K,
14-15 tok/s for a cached 103K prefix, and 13-15 tok/s for a cached 160K prefix on a
Ryzen AI 7 350 / Radeon 860M.

## Pi extensions

In `outputs/pi-extensions/` for the [Pi](https://github.com/earendil-works/pi) coding agent:

- `performance`: shows TTFT and tokens/s in the footer
- `websearch`: Tavily search and page reading
- `read-range`: `/read-range <file> <first-line> <line-count> <question>` prompt plus a local read tool, so the model only pulls the lines it needs

## Methodology notes

- Comparisons are bracketed (control, candidate, candidate, control) because laptop thermals and clock drift can fake a few percent.
- Tokens/s figures are synthetic throughput on specific prompts, not quality scores. Candidate runs often generate different tokens and different MTP work, so these are end-to-end results, not fixed-work kernel percentages.
- Kernel changes are checked against an independent float64 reference. The upstream CPU comparison was inaccurate on the captured long-context fixtures, and the Q1 discrepancy is unresolved (Q1-quantized variants produce numerical mismatches attributed to quantization artifacts corrupting the CPU reference comparison; all kernel changes are validated against float64).
- No sustained generation floor has been established. Allocated context is not the same as populated context, so reports state both.
- Nothing here is a production recommendation or a quality guarantee.

## License

[MIT](LICENSE): use it for anything, no warranty. This covers the scripts, patches and reports in this repo. The model weights and llama.cpp are not included and have their own licenses.
