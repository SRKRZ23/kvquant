# Arrival-rate sweep at 128K, "correct AND on time", one MI300X (2026-12-17)

- Image: `vllm/vllm-openai-rocm:nightly`, vLLM `0.36.0rc1.dev217+g124544149`. Model `Qwen/Qwen3-Coder-Next-FP8`.
- 10 questions per cell, each a unique ~128.9K-token prompt with 4 hidden name/code facts, ~64 output tokens, greedy.
- Arrivals: one seed (133); the same unit-exponential schedule scaled to mean gaps of 60, 30 and 15 s, so the rows are
  comparable. A per-rate tag in each prompt keeps prefix caching from reusing prompts across rates.
- Deadline: TTFT <= 30 s and TPOT <= 100 ms. A request counts only if it is correct AND on time.
- Arms are labeled by the attention backend vLLM printed (`*.effective.txt`):
  `auto_aiter` = bf16 KV, `--attention-backend ROCM_AITER_UNIFIED_ATTN` (linear/MoE stay on Triton);
  `fp8` = fp8 KV, vLLM chose `ROCM_ATTN` (attention block 1088 tokens on this hybrid model, see the server log); `turboquant_4bit_nc` = 4-bit KV, `TURBOQUANT` backend.
- `*_before/after.metrics.txt`: Prometheus snapshots around each cell (inter-token latency histogram etc.).

Summary: `43b_summary.md`. Per-request times: `43b_<arm>_g<gap>.json`.

## Per-miss breakdown (added 2026-12-18)

`pauses_43b.py` reads the per-request JSON and the before/after metrics in this folder (`python3 pauses_43b.py .`);
output in `43b_pauses.md`. Each of the 12 bf16 and 4-bit misses overlaps exactly one other 128K prefill and has
7 to 9 inter-token gaps of 0.5 to 2.5 s (none longer; gap counts come from the server's ITL histogram per cell).
A request misses exactly when the next 128K prompt arrives before it would have finished alone (median on-time
end-to-end time in the 1 req/min cell: about 10.8 s): this rule matches all 60 requests in the six bf16 and 4-bit cells.
