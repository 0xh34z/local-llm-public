# TODO

Active backend: `llama-e73bdeb-vk-qwen4-round6` (rollback: `python3 llm.py --backend-dir llama-e73bdeb-vk-qwen4-round5`).
Details per round: [outputs/qwen4-linux-round/REPORT.md](outputs/qwen4-linux-round/REPORT.md).

## Next kernel targets (batch-4 MTP verify graph, ~56 ms total)

- [ ] Q8_0 Hyper-Connection projections (`m=260,k=8192` and `m=8192,k=256`, ~3.2 ms): share one `quantize_q8_1` pass across projections that read the same input.
- [ ] Q6_K output head at `n=4` (`m=248320`, ~2.4 ms, ~56 GB/s vs ~82 GB/s at `n=1`): a `NUM_COLS=4` pass for `mul_mat_vec_q6_k`.
- [ ] Draft-only output head: requantize the 48K-row draft vocab subset to Q4_K at load time; verify keeps the Q6_K head, so it stays lossless.
- [ ] DeltaNet scan kernel itself (~71 µs x 30 layers, ~59 GB/s).
- [ ] Fuse the 4 small pending-input CPYs after each DeltaNet op (k, v, g, beta), as CUDA does.
- [ ] DeltaNet 32-128 token batches are 2-5% slower since Round 6 (unchunked path); low priority.

## System / config

- [ ] Automate slot / disk prompt caching for long agent sessions (biggest perceived TTFT win).
- [ ] NixOS: memlock unlimited + mlock to stop ~280 major page faults per long prompt; `vm.swappiness=10`.
- [ ] Sustained power: test `power_dpm_force_performance_level=high` on AC.

## Launcher / tooling fixes (review)

- [ ] `img-gen.py`: harden `extract_zip_preserving_symlinks()` (reject `..` escapes and unsafe/absolute symlinks) and make install atomic; reuse `update_backend` / `llm_common` helpers instead of duplicating them.
- [ ] `img-gen.py`: verify downloaded release assets (GitHub `digest`) and model file size/SHA-256, fix HTTP 416 promotion of unverified `.part` files, and confirm `sd-server`/`sd-cli` exist before writing `current.txt`.
- [ ] `img-gen.py`: check PID identity/port in `stop_server()` before signalling; share the safer process check from `llm.py`.
- [ ] `img-gen.py`: syntax-check it in `check_repo.py` / CI (currently only `llm.py` and `outputs/` are compiled).
- [ ] `llm.py`: refuse to start if a live server already owns `work/llama-server.<port>.pid`; avoid overwriting the live PID/meta files on bind failure, and key default logs by port as well as backend.
- [ ] `llm.py`: require flag validation on slot restore when running flags are unavailable (Windows server started outside `llm.py` currently skips flag checks).
- [ ] `llm.py` / `llm.ps1`: align or document default divergence (`llm.py` 102400 ctx / ub 256 / sampling 0.6/0.9/20/0.05 vs `llm.ps1` 163840 / ub 1024); validate `--draft-threads`, `--temp`, `--top-k`.
- [ ] `download_model.py`: verify full SHA-256 on resumed downloads when expected digest is known (currently skipped unless `--verify`); consider promoting `.part` only after verification.
- [ ] `build_optimal.py` / `update_backend.py`: clean up `.tmp` dirs on `sys.exit` (`SystemExit` isn't caught by `except Exception`); catch `TimeoutExpired` in smoke tests.
- [ ] `check_links.py`: include `TODO.md` in local link checks.
- [ ] Add tests for `run_server()` command construction / PID handling, resumed-download verification, and `img-gen.py` safety; extend CI to compile `img-gen.py`.

## Rules

- Keep greedy output and perplexity bit-exact (16x512 PPL on `work/qwen4-linux-round/eval-corpus.txt` = `4.8648`).
- Bracketed A/B (`ctrl -> cand -> cand -> ctrl`) before promoting a change; add the patch to `outputs/build_optimal.py`.
- Do not run `test-backend-ops perf` DeltaNet cases with 4096 tokens on this laptop: they trip the GPU compute timeout and reset the GPU.
