# 30 Qwen2.5-7B-Instruct, FP8 KV cache on one MI300X

vLLM / torch: `0.36.0rc1.dev217+g124544149 2.14.0+rocm10.1.0`. GSM8K test (1,319), greedy, zero-shot chat, max 768 tokens (same harness as 24).

| arm | GSM8K | vs bf16 (95% CI) | KV cache tokens | attention backend | decode TPOT 32K x1 (ms) | out tok/s 2K x64 |
|---|---|---|---|---|---|---|
| bf16 | 0.911 | - | 3,166,208 | ROCM_ATTN | 4.95 | 1595 |
| kv_fp8 | 0.055 | -0.857 (-0.876, -0.836) | 6,332,416 | ROCM_ATTN [kv_cache=fp8] | 4.74 | 1646 |
| kv_fp8_skip0 | 0.912 | +0.001 (-0.011, +0.013) | 6,146,048 | ROCM_ATTN | 63.40 | 1495 |

VERDICT: fp8 KV 0.055 vs bf16 0.911; skip layer 0 -> 0.912 (RESTORED)
