# 48 owed measurements (vLLM 0.36.0rc1.dev355+gbbeefbde4, Qwen2.5-7B-Instruct, fp8 KV + skip layer 0)

| arm | TPOT 32K x1 (ms) | 2K x64 out tok/s | fallback warnings | attention block |
|---|---|---|---|---|
| stock_skip0 | 63.00 | 1537.1 | 1 | 32 |
| aiter_skip0 | 4.58 | 1868.3 | 0 | - |
| patched_skip0 | 4.59 | 1671.2 | 0 | 32 |
| patched_skip0_bs32 | 4.60 | - | 0 | - |

VERDICT 48: workaround under load: AITER unified 1868 tok/s vs stock 1537 vs patched 1671 (1.12x of the best ROCM_ATTN arm); block-size 32 + skip0 on #75569: fallback warnings 0, attention block None, TPOT 4.60 ms vs patched default 4.59 ms -> NO fallback (Scope line WRONG, correct it)
