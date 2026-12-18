# 43c: follow-ups to the 43b arrival-rate sweep (2026-12-18)

Same client, prompts and deadline as `../43b_rate_sweep_crn_dev217/` (Qwen3-Coder-Next-FP8, 128K prompts, 10 requests,
TTFT <= 30 s and mean TPOT <= 100 ms), on vLLM 0.36.0rc1.dev355+gbbeefbde4. All bf16 arms use
`--attention-backend ROCM_AITER_UNIFIED_ATTN`. New in the client (`scripts/goodq_crn.py`): every pause > 0.3 s between
streamed chunks is saved per request (`gaps`, `max_gap_s`), and `--min-tokens`.

| cell (4 req/min unless noted) | correct and on time |
|---|---|
| default prefill chunk (16384), seed 133 | 6/10 |
| `--max-num-batched-tokens 4608` | 6/10 |
| `--max-num-batched-tokens 1152` | 0/10 (every step ~125 ms; TTFT queues to 141 s) |
| default, seed 134 / seed 135 | 7/10 / 2/10 |
| default, 512-token answers (`min_tokens`) | 10/10, same pauses as the 64-token answers |
| fp8 KV on AITER unified, 1 / 2 / 4 req/min | 10/10 / 9/10 / 8/10 (TPOT 7.46 ms, TTFT 6.8 s) |

Tables: `43c_summary.md`, per-request pauses `43c_pauses.md`. Prediction written before the run (in `scripts/run.sh`):
1152-token chunks would put more answers on time. It was wrong.
