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

## Rules

- Keep greedy output and perplexity bit-exact (16x512 PPL on `work/qwen4-linux-round/eval-corpus.txt` = `4.8648`).
- Bracketed A/B (`ctrl -> cand -> cand -> ctrl`) before promoting a change; add the patch to `outputs/build_optimal.py`.
- Do not run `test-backend-ops perf` DeltaNet cases with 4096 tokens on this laptop: they trip the GPU compute timeout and reset the GPU.
