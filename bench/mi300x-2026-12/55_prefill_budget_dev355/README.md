# 55: per-request prefill budget and async scheduling at 4 req/min, 128K (2026-12-18)

vLLM 0.36.0rc1.dev355+gbbeefbde4 on one MI300X. `Qwen/Qwen3-Coder-Next-FP8`, `--attention-backend
ROCM_AITER_UNIFIED_ATTN`, same client, seed-133 arrival schedule, 128K prompts and deadline (TTFT <= 30 s, mean TPOT
<= 100 ms) as `43c_tim_followup_dev355`, n = 10, mean gap 15 s.

| arm | on time |
|---|---|
| default (16K step budget) | 6/10 |
| `--long-prefill-token-threshold 4608` | 6/10 |
| `--long-prefill-token-threshold 2304` | 6/10 |
| `--max-num-batched-tokens 2304` | 2/10 |
| `--async-scheduling` | 6/10 |
| `--async-scheduling --max-num-batched-tokens 2304` | 2/10 |
| fp8 KV + `--long-prefill-token-threshold 4608` | 7/10 |

With the 2304 budget the same four requests miss as on the default, but with no pause over 0.32 s; they decode at 158
to 232 ms per token. Prediction written before the run is in `scripts/run.sh`. Summary: `55_summary.md`; per-request
pauses: `55_pauses.md`.
