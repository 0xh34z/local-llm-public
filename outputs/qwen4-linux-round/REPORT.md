# Qwen4-35B-A3B Linux Optimization Round (December 12, 2026)

Goal: audit every remaining performance lever for `Qwen4-35B-A3B-UD-Q4_K_XL` (`qwen4exp`) on NixOS Linux (Framework Laptop 13, AMD Ryzen AI 7 350 / Radeon 860M `gfx1152`, 64 GB DDR5-5600 split 32 GiB BIOS UMA VRAM + 31 GiB OS RAM, `ttm.pages_limit=13107200`, Mesa 26.3.1 RADV / Vulkan 1.4.363, `platform_profile=performance`, `scaling_governor=performance`), benchmark each hypothesis cleanly, and promote verified winners to [llm.py](../../llm.py).

## Headline Results

Switching from stock **ROCm/HIP `b13115` (`MTP 2`, `-ub 512`)** to **Vulkan (Mesa RADV) `b13171` (`MTP 3`, `-ub 1024`)** delivered a dramatic speedup across every tested context length while running cooler and at lower power:

| Measurement | Old Baseline (`ROCm`) | New Default (`Vulkan RADV b13171`) | Change |
|---|---:|---:|---:|
| Short decode, no MTP (`llama-bench d=0 tg32`) | 19.59 t/s (`b13115`) / 19.74 (`b13171`) | **21.35 t/s** | **+9.0%** vs `b13115` (+8.2% vs `b13171`) |
| 32K decode, no MTP (`llama-bench d=32768 tg32`) | 16.04 t/s (`b13171`) | **19.29 t/s** | **+20.3%** |
| 32K prefill (`llama-bench d=32768 pp512`) | 212.36 t/s (`b13171`) | **232.70 t/s** | **+9.6%** |
| Short server generation, greedy (`192 tok`) | 34.08 t/s (`b13171 MTP 2`) | **37.19 t/s** (`MTP 3`) | **+9.1%** |
| 5K server code-edit prefill / gen (`320 tok`) | 320.1 pp / 31.07 tg (`b13171 MTP 2`) | **322.5 pp** (`-ub 1024`) / **33.55 tg** (`MTP 3`) | **+8.0%** gen (prefill matched) |
| **105K populated generation (`MTP 3`, restored 105,112 ctx)** | **18.91 t/s** (`178.1 ms/cycle`, 34.5 W, 78 °C) | **29.24 t/s** (`119.9 ms/cycle`, 30.0 W, 74 °C) | **+54.6% tok/s (+48.5%/cycle)** |
| **105K cold prefill (`105,116 tok`, `-ub 1024`)** | — (Qwen3.6 ROCm was ~127–137 t/s) | **198.8 t/s** (528.8 s / 8m 49s) | ~1.5× faster than Qwen3.6 baseline |
| **162.4K populated generation (`MTP 3`, 162,424 ctx)** | — (Qwen3.6 patched ROCm was ~15.0 t/s) | **25.07 t/s** (follow-up) / **23.43 t/s** (after extend) | **+67%** above Qwen3.6 160K peak |
| Visible GPU memory pool (`--list-devices`) | 32,768 MiB (`ROCm0`, static UMA) | **64,641 MiB** (`Vulkan0`, unified VRAM+GTT) | **2×** usable GPU memory |

### Why Vulkan Beats HIP on Qwen4 (Reversing the Qwen3.6 Result)

In [vulkan-round/REPORT.md](../vulkan-round/REPORT.md), Vulkan already beat HIP on Radeon 860M matrix multiplies (94–96% of the 81.98 GB/s byte floor) and MTP `draft()` (17.1 vs 23.8 ms), losing *only* because dense 103K/160K attention was slow on Windows Vulkan.

On **`Qwen4-35B-A3B` (`qwen4exp`)**, upstream `llama.cpp` source inspection explains the reversal:
1. Qwen4 uses **Qwen Sparse Attention (`indexer.top_k = 2048`)** on its 10 full-attention layers + 1 MTP layer.
2. **HIP on `gfx1152` (RDNA 3.5) never executes sparse Flash Attention:**
   - `fattn-tile` (`ggml/src/ggml-cuda/fattn.cu:147`, `fattn-tile.cuh:747`) gates sparse support to **GCN only** (`#ifndef GCN -> NO_DEVICE_CODE`).
   - `fattn-mma-f16` (`fattn.cu:220`) gates sparse support to **NVIDIA Turing+ or CDNA MFMA** (`amd_mfma_available`), excluding RDNA 3.5 WMMA.
   - `kv_rows` (PR `#33007`, `fattn.cu:770`) is **NVIDIA Turing+ only**.
   - Result: HIP pays for `LIGHTNING_INDEXER` + `TOP_K_MASK` and then still scans every dense KV position.
3. **Vulkan (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:9794–9811`) enables sparse Flash Attention (`use_sparse = true`) on `AMD_RDNA3`** (including `gfx1152` RADV) starting at `KV >= 4096` for F16 KV (`min_ratio = 2 * top_k`) and `KV >= 32768` for quantized KV (`min_ratio = 16 * top_k`).
4. Measured `tg32` slope between `d=8192` and `d=32768` confirms this directly: **0.119 µs/token on Vulkan vs 0.347 µs/token on ROCm** (~3× flatter scaling).

---

## Tested Backends & Conditions

All measurements ran on AC power (`ac_online: true`, battery charging 82%→94%), NixOS kernel `7.3.7`, `platform_profile=performance`, `scaling_governor=performance`, GPU clocks ~2450–2980 MHz (`sclk`), 2800 MHz (`mclk`), 1500–1800 MHz (`fclk`). Model: `models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24.72 GB) + `...-00002-of-00002.gguf` (11.52 GB, `per_layer_token_embd.weight` in `IQ4_NL`).

| Backend library | Release | SHA-256 |
|---|---|---|
| `libggml-hip.so` | `b13115` (`98c7da373`) | `28925baa5c4eb363f88e878604003ebbccd54fea7649d120f65227889dc9ba5d` |
| `libggml-hip.so` | `b13171` | `5786083510c1e4b8583e408726a86f5f33bcacdb53d00df9df2e1fa61e340465` |
| `libggml-vulkan.so` | `b13171` (stock) | `37d26f118ffcbc0187a29841b167064beb759f6302c1b626ebab8a3902c2c4a3` |
| `libggml-vulkan.so.1.2.0` | `e73bdeb` + PRs `#34419/#34261/#34442/#34476` | `8ce622a33ebeb612d998e159397afbdb3e8ecc59b395089d55f43bff12cbb27f` |

### Byte Floor Calculation (`Qwen4-35B-A3B-UD-Q4_K_XL`)

From the local GGUF headers (calculation):
- Non-routed weights (layers 0–39): `2.020 GB` (includes ~360 MB Q8_0 Hyper-Connections `hc_*` and indexer projections)
- Routed experts (8/256 per token): `0.668 GB` (`UD-Q4_K_XL` upsizes 24 layers of `ffn_down_exps` to `Q6_K` and 17 layers of all experts to `Q5_K`)
- Output head (`output.weight`, `Q6_K`): `0.417 GB`
- DeltaNet recurrent state read/write: `~0.132 GB`
- **1-token main decode floor:** `~3.24 GB/tok` → **39.5 ms** at 81.98 GB/s (+12.3% heavier per token than Qwen3.6's 2.88 GB / 35.2 ms). Vulkan `tg32 @ d=0` (`21.35 t/s` = 46.84 ms) runs at **84% of the pure byte floor**.

---

## Measurements

### 1. `llama-bench` Depth & Version Sweep ([bench-results.json](bench-results.json))

Flags: `-ngl 99 -fa 1 -t 8 -b 2048 -ub 512 -ctk f16 -ctv f16 -lzm auto -r 3`. Bracket check (`rocm-b13171` before vs after) agreed within 0.05% (`19.74` vs `19.73 t/s` at `d=0`; `18.58` vs `18.57 t/s` at `d=8192`).

| Depth | Op | ROCm `b13115` | ROCm `b13171` | Vulkan `b13171` | Vulkan vs ROCm `b13171` |
|---:|---|---:|---:|---:|---:|
| `0` | `tg32` | 19.59 ± 0.14 | 19.74 ± 0.02 | **21.35 ± 0.05** | **+8.2%** |
| `0` | `pp3` | 39.05 ± 0.89 | 39.50 ± 0.91 | **42.50 ± 0.02** | **+7.6%** |
| `0` | `pp4` | — | 47.27 ± 0.06 | **48.69 ± 0.67** | **+3.0%** |
| `0` | `pp512` | 343.85 ± 0.21 | 356.07 ± 1.10 | **356.87 ± 1.45** | +0.2% (+3.8% vs `b13115`) |
| `8192` | `tg32` | 18.56 ± 0.03 | 18.58 ± 0.02 | **20.44 ± 0.00** | **+10.0%** |
| `8192` | `pp4` | — | 45.01 ± 0.20 | **45.18 ± 1.38** | +0.4% |
| `8192` | `pp512` | 303.83 ± 1.20 | 312.06 ± 0.67 | **315.94 ± 1.09** | **+1.2%** (+4.0% vs `b13115`) |
| `32768` | `tg32` | — | 16.04 ± 0.00 | **19.29 ± 0.02** | **+20.3%** |
| `32768` | `pp3` | — | 28.75 ± 3.36 | **33.36 ± 3.89** | **+16.0%** |
| `32768` | `pp4` | — | 33.37 ± 0.46 | **37.04 ± 0.84** | **+11.0%** |
| `32768` | `pp512` | — | 212.36 ± 0.73 | **232.70 ± 1.08** | **+9.6%** |

*Note:* Vulkan's first `pp3 @ d=8192` sample included initial sparse pipeline compilation (`22.46`, then `37.23`, `39.17 t/s`).

### 2. Bracketed Short-Context Server A/B & Sanity Check ([server-backends.json](server-backends.json))

Order: `vk-1`, `rocm-1`, `vk-2` (`b13171`, `MTP 2`, F16 K/V, `-ub 512`, `-lzm off`, `-c 163840`).
- **Bit-identical greedy verification (`greedy_sanity`, 192 tokens Python code, `temp=0`):** all three runs (`vk-1`, `rocm-1`, `vk-2`) produced the **exact same SHA-256 (`76f4037094dc4e9e`)** and identical draft count (`126/130`, 97%).
- **Throughput:** Vulkan pooled `34.52 t/s` vs ROCm `34.08 t/s` on greedy; `31.70` vs `31.07 t/s` on `code_edit_reuse` (5K ctx); on `code_novel` (`temp=0.6`), Vulkan was faster per cycle (`84.6 ms` vs `86.1 ms/cycle`) even though stochastic branching gave different acceptance (`70%` vs `86%`).

### 3. Server Flag A/B Sweep on Vulkan `b13171` ([server-flags.json](server-flags.json))

Start (`lzm-off-mtp2`, ~35 W) vs end (`lzm-off-mtp2-ctrl-end`, ~30 W sustained) drift was ~0.7–1.0% across all 13 fresh server processes.

| Case | Load | `greedy` (192 tok) | `code_novel` (320 tok) | `code_edit` (5K ctx, 320 tok) | `code_edit` prefill | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `lzm-auto-mtp2` | 11.0 s | 34.57 | 27.86 | 31.72 | 289.0 t/s | Baseline (warm page cache) |
| `lzm-off-mtp2` (start ctrl) | 11.0 s | 34.57 | 28.00 | 31.68 | 288.8 t/s | Tied when warm; enables `mlock` |
| `lzm-off-mtp0` (no MTP) | 11.0 s | 21.28 | 21.17 | 20.49 | 306.3 t/s | Baseline without speculation |
| `lzm-off-mtp1` | 11.0 s | 29.27 | 26.89 | 27.96 | 285.0 t/s | Slower than MTP 2/3 |
| **`lzm-off-mtp3`** | 11.0 s | **37.19** | **32.07** | **33.55** | 285.1 t/s | **WINNER (+5.9% to +14.5% vs MTP 2)** |
| `lzm-off-mtp4` | 12.0 s | 38.35 | 30.80 | 31.94 | 283.3 t/s | Wins greedy only; loses sampled (-4–5%) |
| `ngram-mod,draft-mtp` (MTP 2) | 11.0 s | 34.32 | 27.87 | 29.92 | 283.9 t/s | Rejected (lower accept on edits) |
| `ngram-mod,draft-mtp` (MTP 3) | 11.0 s | 37.01 | 31.91 | 32.40 | 282.9 t/s | Rejected (-3.4% on edits vs pure MTP 3) |
| `ngram-cache,draft-mtp` (MTP 2) | 11.0 s | 22.93 | 21.66 | 22.10 | 281.6 t/s | Rejected (-30% regression) |
| `mtp2 + --backend-sampling` | 12.0 s | 34.41 | 28.00 | 31.39 | 280.0 t/s | Rejected (no measurable gain) |
| **`mtp2 + -ub 1024`** | 12.0 s | 34.31 | 27.83 | 31.07 | **322.5 t/s** | **WINNER (+12–15% prefill)** |
| `mtp2 + -ctk/-ctv q8_0` | 11.0 s | 34.48 | 29.30 | 31.99 | 278.8 t/s | Viable (see 65K KV test below) |
| `lzm-off-mtp2-ctrl-end` | 12.0 s | 34.23 | 27.81 | 31.39 | 279.5 t/s | End control (-0.9% thermal settle) |

### 4. Deep-Context KV Precision: Vulkan `f16` vs `q8_0` at `d=65536` ([deep-65k-kv.json](deep-65k-kv.json))

Flags: `llama-bench -dev Vulkan0 -ngl 99 -fa 1 -ub 1024 -lzm off -r 3 -d 65536` (above Vulkan's `32768` sparse threshold for quantized KV).

| Metric (`d=65536`) | Vulkan `f16` KV | Vulkan `q8_0` KV | Change |
|---|---:|---:|---:|
| `tg32` | 18.02 ± 0.05 t/s | **18.53 ± 0.01 t/s** | **+2.8%** |
| `pp512` | 174.33 ± 1.96 t/s | **177.02 ± 0.56 t/s** | **+1.5%** |
| `pp4` | 31.11 ± 0.63 t/s | **31.56 ± 1.71 t/s** | +1.4% |

Unlike ROCm (where Q8 KV lost ~25% on Qwen3.6), Vulkan `q8_0` KV is **slightly faster** than `f16` above 32K while halving KV RAM (~2.1 GiB vs ~4.1 GiB at 163K). Keep **`f16`** as the lossless default (it also activates sparse FA earlier, from 4K–32K), and use **`--kv-cache q8_0`** when pushing context past 163K (e.g., 256K–384K).

### 5. Populated 105K & 162K Context Server Runs ([deep-102k-vulkan.json](deep-102k-vulkan.json), [deep-102k-rocm-restored.json](deep-102k-rocm-restored.json), [deep-160k-vulkan.json](deep-160k-vulkan.json))

All runs used `b13171`, `MTP 3`, F16 K/V, `-c 163840`, `-lzm off`. The 105,242-token snapshot (`vk-102k-f16.bin`, 3.267 GB) was saved once in **0.94 s** and restored in **0.95–1.09 s** across both Vulkan and ROCm.

| Context & Case | Backend | New Prompt | Prompt Speed | Gen (256 tok) | Draft Accept | Power / Temp |
|---|---|---:|---:|---:|---:|---:|
| **105,116 cold** (needle check) | Vulkan (`-ub 1024`) | 105,116 | **198.8 t/s** (528.8 s) | **29.37 t/s** (127 tok) | 91/105 (87%) | 30.0 W / 72 °C |
| **105,112 restored** (`-ub 1024`, start/end) | Vulkan | 78 | 49.5 t/s (1.58 s) | **29.24 t/s** (`119.9 ms/cyc`) | 183/214 (86%) | 30.0 W / 74 °C |
| **105,112 restored** (`-ub 512`) | Vulkan | 78 | 49.7 t/s (1.57 s) | **29.34 t/s** | 183/214 (86%) | 30.7 W / 74 °C |
| **105,112 restored** (`-ub 1024`) | **ROCm** | 78 | 58.3 t/s (1.34 s) | **18.91 t/s** (`178.1 ms/cyc`) | 180/220 (82%) | 34.5 W / 78 °C |
| **162,424 extend** (+57,316 tok) | Vulkan (`-ub 1024`) | 57,316 | **145.5 t/s** (394.0 s) | **23.43 t/s** | 170/251 (68%) | 29.9 W / 73 °C |
| **162,424 follow-up** | Vulkan (`-ub 1024`) | 95 | 61.9 t/s (1.53 s) | **25.07 t/s** | 176/236 (75%) | 30.2 W / 74 °C |

**Retrieval sanity at extreme context:**
- At **105,116 tokens**, Vulkan correctly retrieved both needles (`compute_metric_42`: `scale=9.6, const=3`; `compute_metric_777`: `scale=13.3, const=10`).
- At **162,424 tokens**, Vulkan correctly retrieved `compute_metric_1500` (`scale=5.6, const=5`).
- Note on slot compatibility: changing `--draft-tokens` changes the DeltaNet recurrent row width (`state_read_data: mismatched r row size`), so slots must be restored with the same `--draft-tokens`.

---

## Changes Applied to Repository Scripts

1. **[llm.py](../../llm.py):**
   - Added `--backend {vulkan,rocm}` (default **`vulkan` on Linux**, `rocm` on Windows), automatic NixOS `libvulkan.so.1` + `/run/opengl-driver/lib` resolution, and per-backend active tracking (`work/backends/current-vulkan.txt` vs `current.txt`).
   - Updated defaults to verified winners: **`--draft-tokens 3`** and **`--micro-batch-size 1024`** (with `--draft-tokens 1..6` supported).
   - Added GGUF header auto-detection (`has_embedded_mtp`) for `*.nextn_predict_layers > 0`.
   - Exposed `--lazy-mode {auto,on,off}`, `--load-mode`, `--spec-type`, `--backend-sampling`, and `--no-reasoning-preserve`.
2. **[outputs/update_backend.py](../update_backend.py):**
   - Added `--backend {rocm,vulkan}` support with NixOS Vulkan library lookup.
   - Fixed smoke-test bug where embedded-MTP models without `'MTP'` in the filename skipped `--spec-type draft-mtp`.
3. **[outputs/Start-ROCmServer.ps1](../Start-ROCmServer.ps1):**
   - Fixed the same MTP auto-detection bug on Windows by inspecting `nextn_predict_layers` in the GGUF header.

---

### 6. Vulkan Hardware-Timestamp Roofline Audit at 105K (`GGML_VK_PERF_LOGGER=1`)

Profiling a restored 105,472-token `MTP 3` generation (128 tokens, `mean len = 3.50`, `acc per pos = 0.917, 0.833, 0.750`) with Vulkan's hardware timestamp queries shows where every millisecond of an MTP-3 cycle goes:

| Cycle component | GPU time | Share | Bandwidth / Notes |
|---|---:|---:|---|
| Verify (4 tokens, main model) | **93.22 ms** | 78.7% | Routed experts `35.56 ms`, Dense `29.18 ms`, Indexer/TopK/GetRows `9.10 ms`, Output head `5.36 ms`, Sparse FA `3.72 ms`, DeltaNet `2.41 ms` |
| MTP catch-up (4 tokens, no head) | **3.39 ms** | 2.9% | Dense `0.97 ms`, Routed `0.92 ms`, Indexer/TopK/GetRows `0.86 ms`, Sparse FA `0.43 ms` |
| 3 × MTP draft (1 tok each, with head) | **21.81 ms** (`3 × 7.27 ms`) | 18.4% | `output.weight` alone is `3 × 5.05 ms = 15.15 ms` |
| **Total GPU kernel time** | **118.42 ms** | **100%** | Unprofiled wall time = **119.9 ms/cycle** → host/sync overhead is only **1.5 ms (1.2%)** |

Key roofline numbers (compared against 81.98 GB/s measured STREAM and 89.6 GB/s theoretical dual-channel DDR5-5600):
- **`output.weight` (`Q6_K`, 417.2 MB, 4×/cycle = 20.51 ms = 17.3% of cycle):** runs at **82.5 GB/s** (**92.1% of theoretical DDR5-5600 peak** — fully memory-bandwidth saturated).
- **Large `MUL_MAT_ID` (`q4_K`/`q5_K`, `k=2048`) and dense `q8_0` projections:** run at **75–80 GB/s** (92–98% of STREAM).
- **Remaining kernel headroom identified by timestamps:**
  1. **`GET_ROWS`:** `5.63 ms` (verify) + `0.52 ms` (catch-up) + `3 × 0.55 ms` (drafts) = **7.80 ms/cycle (6.6%)**. Upstream open PR `#34419` (*vulkan: faster get_rows for short rows*, targeting `qwen4exp` QSA) speeds this up 3–5× (~5–6 ms/cycle = **~+5% free gain** once merged).
  2. **Small-K `ffn_down_exps` (`k=512`, `q5_K`/`q6_K`):** runs at 66–72 GB/s (~2.2 ms headroom; related to open PR `#34261`).
  3. **Hyper-Connection projections (`hc_*_down_inject` `m=260,k=8192` & `hc_*_up` `m=8192,k=256`):** run at 53–55 GB/s (~2.3 ms headroom).
  4. **`TOP_K K=512` (`0.92 ms/cycle`):** minor ~0.3 ms headroom in open PR `#34442`.
- **Safe `GGML_VK_*` env knobs tested (`d=0` `llama-bench`):** `GGML_VK_FORCE_MMVQ`, `GGML_VK_DISABLE_MMVQ`, `GGML_VK_FORCE_STREAM_K`, and `GGML_VK_DISABLE_STREAM_K` were all within noise (`tg32` 21.26–21.31 vs 21.35 t/s; `pp512` 355.7–358.5 t/s). **Do not set `GGML_VK_PREFER_HOST_MEMORY=1`** when BIOS UMA reserves 32 GiB static VRAM: forcing 24 GB weights + 11.5 GB PLE into the remaining 31 GiB OS RAM triggers the Linux OOM killer.

### 7. MTP Early-Stop (`--spec-draft-p-min`), `n_max 3..6` & Probabilistic Sampling ([mtp-pmin-sweep.json](mtp-pmin-sweep.json), [mtp-105k-pmin.json](mtp-105k-pmin.json))

| Case | `greedy` (192) | `code_novel` (320) | `code_edit` (5K, 320) | 105K sampled (256) | Notes |
|---|---:|---:|---:|---:|---|
| **`mtp3-p0.0`** (start/end ctrl) | **37.40 / 36.93** | **32.13 / 31.87** | 34.93 / 34.59 | **29.39** (86%) | **Best all-round default** |
| `mtp3-p0.4` | 37.58 | 31.59 | 34.86 | 29.40 (86%) | Virtually identical to `p=0.0` |
| `mtp3-p0.6` | 37.03 | 32.03 | 35.28 | 28.99 (88%) | Slight loss at 105K (-1.4%) |
| `mtp3-prob` (probabilistic) | 37.02 | 28.61 | 36.07 | 28.30 (80%) | Slower on novel (-11%) & 105K (-3.7%) |
| `mtp4-p0.6` / `p0.75` | 37.43 / 37.24 | 26.83 / 28.00 | 35.91 / 36.04 | — | Wins edits (+3.5%), loses novel (-12–16%) |
| `mtp5-p0.5` | **39.79** | 27.83 | 37.22 | — | Wins greedy/edits (+7%), loses novel (-13%) |
| `mtp6-p0.65` | 35.77 | 29.48 | **37.96** | — | Fastest on heavy edits (+9.2%), loses novel (-8%) |

### 8. Sidecar & Update Audit: Dec 7 MTP & DFlash-2 ([dflash2-sweep.json](dflash2-sweep.json))

- **Dec 7 updated MTP layer:** Verified byte-for-byte size match (`24,719,106,144` bytes) between local `UD-Q4_K_XL` and current `unsloth/Qwen4-35B-A3B-GGUF` — the Dec 7 MTP update (which lifted mean accepted length from 2.51 to 3.07) is already present.
- **DFlash-2 block-diffusion drafter (`unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-{Q4_K_M,Q8_0}.gguf`, 230 / 412 MiB):** Tested natively via `--spec-type draft-dflash2` on `b13171` Vulkan against built-in Dec 7 `MTP 3` (`UD-Q4_K_XL`, `-ub 1024`).

| Speculator | `greedy` (192) | `code_novel` (320) | `code_edit` (5K, 320) | Verdict |
|---|---:|---:|---:|---|
| **`MTP 3` (built-in Dec 7, start/end)** | **37.11 / 36.69** (96%) | **32.04 / 31.69** (78%) | **33.61 / 32.66** (87%) | **WINNER (+23% to +49% on sampled code)** |
| `DFlash-2 Q8_0 (n=4)` | 37.02 (77%) | 24.43 (42%) | 21.10 (36%) | Ties greedy only; loses sampled (-23% to -36%) |
| `DFlash-2 Q4_K_M (n=2)` | 31.95 (80%) | 26.05 (56%) | 23.31 (50%) | Rejected |
| `DFlash-2 Q4_K_M (n=3)` | 33.10 (71%) | 24.70 (45%) | 22.52 (41%) | Rejected |
| `DFlash-2 Q4_K_M (n=7)` | 25.64 (44%) | 18.12 (27%) | 15.08 (21%) | Rejected |

Because verifying rejected tokens on a 256-expert MoE at 82 GB/s reads ~8/256 experts per token (~11 ms each), DFlash-2's lower sampled acceptance (36–56% vs MTP's 78–87%) hurts severely on this iGPU. Rejected DFlash-2 files were moved to `work/qwen4-linux-round/rejected-drafters/`.

### 9. Locally Built Patched Vulkan Backend ([vk-patched-vs-stock.json](vk-patched-vs-stock.json), [vk-qwen4-prs.patch](vk-qwen4-prs.patch))

Built `llama.cpp` `e73bdeb` via `nix-shell` (`cmake`, `ninja`, `shaderc`, `vulkan-headers`, `vulkan-loader`, `gcc 16.2`) with four open upstream Vulkan PRs cleanly applied:
- `#34419` (`vulkan: faster get_rows for short rows`)
- `#34261` (`vulkan: use the idle thread groups for small-K K-quant mat-vec`)
- `#34442` (`vulkan: optimize topk_nary_search and nary vs radix heuristic`)
- `#34476` (`vulkan: add bfloat16 support for conv_2d_dw`)
*(PR `#28507` targets the scalar FA path without coopmat; RDNA 3.5 `gfx1152` uses coopmat1 and does not hit that path.)*

**Bracketed `stock-1 → patched-1 → patched-2 → stock-2` on `UD-Q4_K_XL` (`MTP 3`, `-ub 1024`):**
- **100% bit-exact SHA-256 output parity** on all four prompts (105K: `6e32a977d0b3bf3b`, greedy: `76f4037094dc4e9e`, novel: `cc36e445bb1cf73a`, 5K edit: `385e69993594a43a`) with identical draft counts.
- **Consistent +1.4% to +2.4% speedup** across all four workloads (clean thermal-settled `patched-2` vs `stock-2`, both ~30.0 W):
  - 105K sampled: `29.12 → 29.62 t/s` (**+1.7%**)
  - Short greedy: `37.33 → 37.98 t/s` (**+1.7%**)
  - Short `code_novel`: `30.64 → 31.15 t/s` (**+1.7%**)
  - 5K `code_edit_reuse`: `34.29 → 34.72 t/s` (**+1.3%**)
- **Per-op GPU timestamp deltas:** `MUL_MAT_ID q6_K k=512`: `9.22 → 8.10 ms` (**-13.8%**); `TOP_K K=512`: `0.75 → 0.19 ms` (**4.0× faster**); `CONV_2D_DW`: `16.1 → 10.8 µs`. Installed under `work/backends/llama-e73bdeb-vk-qwen4-patched` and set active in `work/backends/current-vulkan.txt`.

### 10. Minimal-Loss Lighter Quant (`GSQ-RCO IQ3_XXS`) & 256K `q8_0` KV ([gsq-rco-vs-ud4.json](gsq-rco-vs-ud4.json), [gsq-256k-check.json](gsq-256k-check.json))

Tested **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, 15.54 GB)** — a gradient-optimized mixed-precision GGUF (published 100.2% BF16 task-average recovery across AIME25, GPQA-Diamond, LiveCodeBench v6, Terminal-Bench 2.1, and DeepSWE 1.1; BF16 `token_embd`), sharing the existing 11.52 GB `IQ4_NL` shard 2 via symlink.

- **Active 1-token weight budget:** `2.292 GB` vs `UD-Q4_K_XL`'s `3.106 GB` (**-26.2%**, and routed experts **-43.4%**: `0.378` vs `0.668 GB/tok`).

| Metric (Patched Vulkan, `MTP 3`, `-ub 1024`) | `UD-Q4_K_XL` (24.72 GB) | **`GSQ-RCO IQ3_XXS` (15.54 GB)** | Change |
|---|---:|---:|---:|
| **Local Perplexity** (16 chunks = 8,192 tok Python+Markdown) | `4.9176 ± 0.1939` | **`4.8786 ± 0.1921`** | **-0.79% (lower = better)** |
| `llama-bench tg32 @ d=0` (no MTP) | 21.24 t/s | **25.46 t/s** | **+19.9%** |
| `llama-bench tg32 @ d=8192` | 20.33 t/s | **23.97 t/s** | **+17.9%** |
| `llama-bench tg32 @ d=32768` | 19.45 t/s | **22.79 t/s** | **+17.2%** |
| `llama-bench pp4 @ d=0 / 8K / 32K` | 49.49 / 45.42 / 40.54 | **57.78 / 52.15 / 45.00** | **+11.0% to +16.8%** |
| Server `MTP 3` `greedy_sanity` (192 tok) | 37.26 t/s | **38.34 t/s** | **+2.9%** |
| Server `MTP 3` `code_novel` (320 tok) | 32.33 t/s | **34.80 t/s** | **+7.6%** |
| Server `MTP 3` `code_edit_reuse` (5K, 320 tok) | 33.61 t/s | **39.44 t/s** (98% acc) | **+17.3%** |
| GPU model weights (`Vulkan0`) | ~23.3 GiB | **13.8 GiB** | **-9.5 GiB VRAM** |
| Trade-off: `llama-bench pp512 @ d=0 / 8K / 32K` | **342.7 / 303.5 / 225.4** | 304.0 / 267.5 / 204.2 | -9.4% to -11.9% (IQ3 dequant ALU) |

- **256K context verification (`-c 262144 -ctk q8_0 -ctv q8_0`):**
  - Memory footprint: only **18,454 MiB** on `Vulkan0` (`13,837` model + `3,474` KV + `1,143` compute; **41,962 MiB free**!) and `12,128 MiB` Host.
  - 33K cold prefill + 2-needle NIAH (`compute_metric_42` = `9.6 / 3`, `compute_metric_333` = `11.0 / 8`): **2/2 exact**, `239.1 t/s` prefill, **`35.42 t/s`** greedy decode, **`31.64 t/s`** sampled follow-up!
- **System check (`ulimit -l`):** currently `8192` KiB (8 MiB), so `--load-mode mmap+mlock --lazy-mode off` requires raising `LimitMEMLOCK` / `security.pam.loginLimits` in NixOS if you want to pin the 11.5 GB PLE table against eviction.

---

## Remaining Opportunities (Not Changed Here — System / Hardware / Upstream)

| Opportunity | Potential Gain | Notes & Tradeoffs |
|---|---|---|
| **Higher-precision n-gram engram (`Q5_1` 15.4 GB or `Q8_0` 21.8 GB)** | Higher factual/coding fidelity at **0 tok/s cost** | `engram-Q8_0` cuts engram RMSE 14× (`0.0758 → 0.0053`) with zero GPU VRAM/decode penalty — best paired with lowering BIOS UMA so Linux has >31 GiB OS RAM. |
| **BIOS UMA carveout (32 GiB → Auto/4 GiB) + NixOS `LimitMEMLOCK` / GPU DPM** | +28 GiB OS RAM, no host OOM pressure, steady clocks | Vulkan RADV already exposes all 64 GiB via GTT (`ttm.pages_limit=13107200`). Raising `security.pam.loginLimits` (`memlock unlimited`) unlocks `--load-mode mmap+mlock --lazy-mode off`; setting `/sys/class/drm/card1/device/power_dpm_force_performance_level` to `high` on AC avoids clock ramp dips. |
| **Hardware ceiling (DDR5 speed & APU power cap)** | Prefill +5–10%; decode capped by DDR5-5600 | Large kernels already pull 82.5 / 89.6 GB/s (92% of DDR5-5600 theoretical peak); raising sustained PPT above 30 W (e.g., 35–40 W via `ryzenadj`, temps were 72–79 °C) mainly boosts compute-bound prefill. |
| **Optional edit/refactor mode (`--draft-tokens 5 --draft-p-min 0.5`)** | +7–9% on repetitive code edits | Available in [llm.py](../../llm.py); keep default `--draft-tokens 3` (`p_min=0.0`) for general/novel coding. |
| **`--no-reasoning-preserve` for Pi** | Lower context growth & TTFT over multi-turn sessions | Available via `python3 llm.py --no-reasoning-preserve`. |
| **Upstream PR `#32303` (automatic disk prompt cache)** | Zero manual `--slot save/restore` | Replaces manual slot snapshots once merged. |

## Round 2: optimal Vulkan build + trimmed MTP draft vocab (2026-12-12)

Default is now `llama-c01ae7b-vk-qwen4-optimal` (`work/backends/current-vulkan.txt`) with
`--spec-draft-vocab work/qwen4-linux-round/draft-vocab/en-code-nl48.json` (`DRAFT_VOCAB` in `llm.py`).
Fallback: `python3 llm.py --backend-dir llama-e73bdeb-vk-qwen4-patched` (vocab is skipped automatically) or `--draft-vocab ''`.

Build contents: round-1 PRs (#34419 #34261 #34442 #34476) + #34454 (UMA upload), #34202 (shared draft buffer),
#31031 (trimmed draft vocab) — `vk-qwen4-prs-round2.patch`; plus local row-group MMV shaders for IQ2/IQ3 types and
mul_mat_vecq for small-k (MoE expert) matrices, four-row MMV for type index 3 on RDNA3/4 — `vk-iq-rowgroup.patch`.

Correctness: `test-backend-ops -b Vulkan0 -o MUL_MAT,MUL_MAT_ID`: 4533 OK / 0 FAIL (incl. IQ k=256 row-group cases).
Greedy output SHA-256 identical across v1 / opt / opt+nl48 (`4f76d99a`); code_edit identical everywhere.
`upstream/code32.json` changes greedy output → rejected.

Decode t/s, GSQ-RCO IQ3_XXS, MTP 3, f16 KV, -ub 1024, mean of 2 bracketed rounds (`optimal-build.json`):

| request        | v1 (e73bdeb) | opt   | opt+nl48 | Δ vs v1 |
|----------------|-------------:|------:|---------:|--------:|
| greedy_sanity  | 39.1         | 40.3  | **45.2** | +16%    |
| code_novel     | 35.2         | 35.1  | **41.2** | +17%    |
| code_edit (5K) | 41.4         | 42.6  | **48.4** | +17%    |
| dutch_explain  | 19.8         | 21.0  | **22.6** | +14%    |

Smoke test `python3 llm.py`: ready in 11 s, 50.3 t/s on a Dutch→code prompt (92% draft acceptance).
Note: sampled (temp 0.6) outputs of the opt build are not bit-reproducible run-to-run. Greedy output is reproducible
for the short English/code prompts above, but NOT for longer Dutch greedy generations: three identical requests give three
different texts on every build tested, including the round-1 v1 build with adaptive drafting off (low MTP acceptance means
many partial-accept rollbacks; the divergence is pre-existing Vulkan/MTP behaviour, not caused by these patches).

## Round 3: adaptive MTP draft length for Dutch / non-English prose (2026-12-12)

Problem: MTP accepts only ~27-30% of Dutch draft tokens at n_max 3, so Dutch decode (~23.7 t/s) was *slower* than
no speculation (25.8 t/s). Sweep (`dutch-sweep.json`): n1 is best for Dutch (28.7 t/s) but costs code ~20%.
Per-request `speculative.n_max` is ignored by draft-mtp in this build.

Fix (`server-adaptive-draft.patch`, backend `llama-c01ae7b-vk-qwen4-adaptive`, now in current-vulkan.txt):
draft-mtp honours the per-call draft cap; llama-server keeps a per-slot EMA (α 0.15) of the draft acceptance rate and
lowers the cap by 1 below 45% / raises it by 1 above 75% (max = --spec-draft-n-max, ≥8 verify steps between changes,
reset per request). Disable with `LLAMA_SPEC_ADAPTIVE=0`.

Decode t/s, mean of 2 bracketed rounds (`adaptive-draft.json`):

| request          | fixed n3 | adaptive n3 | Δ      |
|------------------|---------:|------------:|-------:|
| code_novel       | 45.2     | 44.0        | -2.6%  |
| code_edit (5K)   | 48.9     | 48.5        | -0.8%  |
| nl1 t0.6 / t0.0  | 22.8 / 24.4 | 27.9 / 28.3 | +22% / +16% |
| nl2 t0.6 / t0.0  | 24.0 / 23.4 | 27.5 / 27.7 | +15% / +18% |

adaptive n4 was not better overall (code_novel 43.4, code_edit 50.3, Dutch ≈ same). Live `python3 llm.py`: Dutch 27.5 t/s, code 40.4 t/s.
Fallback: `python3 llm.py --backend-dir llama-c01ae7b-vk-qwen4-optimal` (fixed draft length).

## Reproducible build (`python3 llm.py --build-optimal`)

`outputs/build_optimal.py` clones upstream llama.cpp at `e73bdeb3`, applies the four patches in this folder in order
(vk-qwen4-prs, vk-qwen4-prs-round2, vk-iq-rowgroup, server-adaptive-draft), builds with Vulkan + native CPU + LTO, installs
to `work/backends/llama-e73bdeb-vk-qwen4-adaptive`, smoke-tests (`--list-devices`, `--spec-draft-vocab` present) and activates it.
On NixOS the toolchain comes from `nix shell` automatically. The patched tree is byte-identical to the hand-built source
(43 files compared). Fresh build on this laptop: 2 min 12 s (toolchain already cached). Greedy code output and speed match
the hand-built backend exactly (43.3 t/s, same SHA-256); Dutch matches within run-to-run variation (27.2-28.0 t/s).
The draft vocabulary now lives in the repo at `vocab/qwen4-en-code-nl48.json` and is only used for `Qwen4-*` models.
