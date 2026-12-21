# 89: DeepSeek-V2-Lite-Chat fp8 KV vs bf16 KV on MI300X, GSM8K full test (1,319), greedy

| cell | backend (server log) | runs | acc per run | mean | errors |
|---|---|---|---|---|---|
| base_triton | TRITON_MLA | 3 | 0.6945, 0.6861, 0.7096 | 0.6967 | 0 |
| fp8_triton | TRITON_MLA | 3 | 0.6922, 0.6785, 0.6861 | 0.6856 | 0 |
| base_aiter | ROCM_AITER_MLA | 3 | 0.7119, 0.6907, 0.7005 | 0.7010 | 0 |
| fp8_aiter | ROCM_AITER_MLA | 3 | 0.7089, 0.6998, 0.7066 | 0.7051 | 0 |

| backend | fp8 - base (pp) | 95% CI (pp) | gate (< -3 pp and CI excludes 0) |
|---|---|---|---|
| triton | -1.11 | [-2.55, +0.33] | no |
| aiter | +0.40 | [-1.16, +1.90] | no |

Backends: taken from each server log's "Backends selected" table (27/27 attention layers), see 89_backends_from_server_logs.txt; the summarizer missed the new table format.

Reference: idea 70 (12-19, nightly dev409, 500 questions, 1 run): base auto 0.726, fp8 auto 0.684, base ROCM_AITER_MLA 0.714.

VERDICT drop NOT confirmed (triton -1.1 pp, aiter +0.4 pp): the 12-19 -4.2 pp was a single-run result
