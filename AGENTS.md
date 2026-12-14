# Agent setup guide

Goal: get a local llama.cpp server running with an AMD GPU (tested on gfx1152 / Radeon 860M). Windows uses ROCm 10.0 wheels via PowerShell (or `python llm.py`); Linux uses Vulkan via `llm.py` (see *Linux* at the end). Run everything from the repository root. Python 3.11+ must be on `PATH`.

## Steps (Windows)

1. **Model.** `.\llm.ps1 -DownloadModel` downloads the recommended ~27 GB model (Qwen4-35B-A3B GSQ-RCO IQ3_XXS: shard 1 from ISTA-DASLab, shard 2 from unsloth, linked under the GSQ name) into `models\` (resumable, size/SHA-256 verified; re-run if interrupted). Any other `.gguf` placed in `models\` also works: pass `-Model models\<file>.gguf` (or set `$ModelName` at the top of `llm.ps1`).
2. **Backend.** `.\llm.ps1 -Update` does all of this:
   - creates `work\rocm10-runtime` (isolated ROCm runtime, large pip download) if missing;
   - downloads the newest official llama.cpp Windows ROCm release into `work\backends\`;
   - smoke-tests it with the model (starts a server on port 9939, waits up to 5 min for `/health`);
   - only on success writes the folder name to `work\backends\current.txt`.
   - Other GPU: pass `-Gfx gfxNNNN` (or `python outputs\update_backend.py --gfx gfxNNNN --model models\<file>.gguf`).
   - Pin or roll back (Qwen4 requires `b12969+`): `.\llm.ps1 -Update -Tag b13171` (`b11888` is for historical Qwen3.6 reports only).
3. **Run.** `.\llm.ps1` starts the server on `http://127.0.0.1:9931` (ROCm0, MTP 3, `-ub 1024`). Stop when idle with `.\llm.ps1 -Stop`.

## Success check

`Invoke-RestMethod http://127.0.0.1:9931/health` returns status ok. The first model load takes a minute or more.

## Notes

- `llm.py` (Linux/Windows) and `llm.ps1` default to `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (sharded, both shards in `models\`, set by `MODEL_NAME` / `$ModelName`). The previous default, UD-Q4_K_XL, is available via `python outputs\download_model.py --variant ud-q4_k_xl` (or `--download-model --variant ud-q4_k_xl`); GSQ-RCO IQ3_XXS measured lower perplexity and +16-20% decode on both ROCm and Vulkan (see `outputs\qwen4-linux-round\REPORT.md`). That GGUF contains its own MTP layer (`blk.40.nextn.*`), so `MTP_HEAD_NAME` is empty and full GGUF KV metadata inspection (`*.nextn_predict_layers > 0`) enables speculative decoding automatically on both Linux and Windows even though the file name has no `MTP` marker; a separate head is still supported via `--mtp-head`. Qwen4 needs llama.cpp b12969 or newer. `llm.ps1` / `Start-ROCmServer.ps1` do not pass a separate head.
- MTP speculative decoding is enabled automatically when the model file name contains `MTP` or GGUF metadata defines `*.nextn_predict_layers > 0`. Override with `-Speculative off|mtp` (`--speculative off|mtp` in `llm.py`).
- If the smoke test fails, read `work\update-smoke-test-rocm.log` (or `work/update-smoke-test-vulkan.log` for Vulkan). The previous backend stays active. Server logs go to `work/logs/`.
- `work\`, `models\*` and `*.gguf` are gitignored. Do not commit them.
- The `outputs\` folder holds runtime helper scripts, checks/tests, Pi extensions, and benchmark evidence from one machine. The patched-DLL build in `BUILD.md` step 3 and everything under `Start-KVSplitServer.ps1` are optional historical Qwen3.6 builds needing Visual Studio Build Tools, CMake, Ninja and a HIP SDK. Skip them unless asked to reproduce those reports.
- Do not run `llama-server` with a context larger than the machine's memory allows; the Windows default 163840 tokens with F16 KV needs about 24 GB of unified memory at 103K populated context (`llm.py` defaults to 102400 so the desktop stays smooth on Vulkan). Lower it with `-Context 32768` (`--context 32768` in `llm.py`).
- Verify repo changes locally with `python3 outputs/check_repo.py` (cross-platform) or `.\outputs\Check-Repo.ps1` (Windows).

## Linux

1. `python3 llm.py --download-model` (same model as above).
2. `python3 llm.py --build-optimal` builds the patched llama.cpp Vulkan backend (pinned commit + patches in `outputs/qwen4-linux-round/`), smoke-tests (device + draft-vocab + model load if present) and activates it. On NixOS the toolchain comes from `nix shell`; elsewhere install cmake, ninja, a C++ compiler, glslc, pkg-config and the Vulkan headers. `python3 llm.py --update` installs a stock release instead (slower).
3. `python3 llm.py` starts the server on `http://127.0.0.1:9931` (Vulkan, MTP 3 with adaptive draft length, trimmed draft vocabulary from `vocab/`).
