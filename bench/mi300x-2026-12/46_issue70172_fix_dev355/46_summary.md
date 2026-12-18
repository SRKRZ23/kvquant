# 46 ROCM_ATTN decode with --kv-cache-dtype-skip-layers: stock vs patched (candidate fix for vllm#70172)

vLLM / torch / Python, GPU: `0.36.0rc1.dev355+gbbeefbde4 2.14.0+rocm10.1.0 3.14.10 gfx942`. Patch: `46_rocm_fallback/46_fix.diff` (decode gate only).

## Probes (in-process, eager, 2 prompts x 64 tokens)

| probe | native decode calls | layouts seen (site, dtype, K stride[0:2], packed?, kernel-compatible?) | error |
|---|---|---|---|
| stock_skip0 | 0 | do_kv_cache_update bfloat16 [32768, 4096] N/-; chunked_prefill_paged_decode bfloat16 [32768, 4096] N/-; do_kv_cache_update uint8 [32768, 4096] N/-; chunked_prefill_paged_decode float8_e4m3fnuz [32768, 4096] N/- | - |
| patched_skip0 | 3864 | do_kv_cache_update bfloat16 [32768, 4096] N/Y; decode_gate(patched) bfloat16 [32768, 4096] N/Y; do_kv_cache_update uint8 [32768, 4096] N/Y; decode_gate(patched) float8_e4m3fnuz [32768, 4096] N/Y | - |
| stock_fp8 | 3864 | do_kv_cache_update uint8 [8192, 2048] Y/-; chunked_prefill_paged_decode float8_e4m3fnuz [8192, 2048] Y/- | - |

Greedy text, stock vs patched skip0: 2/2 prompts identical (bitwise identity not expected: different kernels).

## Kernel tests

- `pr_stock`: 16 failed, 473 deselected, 36 warnings in 13.02s
- `pr_patched`: 16 passed, 473 deselected, 4 warnings in 7.52s
- `diag_stock`: 16 failed, 1 warning in 8.41s
- `diag_patched`: 16 passed, 1 warning in 7.43s
- `file_patched`: 425 passed, 64 skipped, 4124 warnings in 1052.65s (0:17:32)

Top device kernels, probe stock_skip0 (3K context, 64 decode steps):

| kernel | device ms | calls |
|---|---|---|
| `vllm::unified_attention_with_output` | 341.3 | 1792 |
| `kernel_paged_attention_2d.kd` | 329.3 | 1792 |
| `_rocm_C::wvSplitK` | 210.5 | 7120 |
| `void wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>(int, int, int, int, in` | 210.5 | 7120 |
| `aten::mm` | 60.2 | 84 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x384x32_MI16x16x1_SN_LDSB1_AFC` | 38.3 | 28 |

Top device kernels, probe patched_skip0 (3K context, 64 decode steps):

| kernel | device ms | calls |
|---|---|---|
| `_rocm_C::wvSplitK` | 213.3 | 7120 |
| `void wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>(int, int, int, int, in` | 213.3 | 7120 |
| `aten::mm` | 60.5 | 84 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x384x32_MI16x16x1_SN_LDSB1_AFC` | 38.3 | 28 |
| `aten::add` | 37.9 | 7168 |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c1` | 36.7 | 7112 |

## Servers (32K context, prefix caching on)

TPOT = mean of 2 runs x 3 requests (run means in brackets). GSM8K = chat harness, 1,319, greedy; lm_eval = gsm8k 5-shot strict-match.

| arm | model | config | backend | KV layout | fallback warnings | KV tokens | TPOT 32K x1 (ms) | out tok/s 2K x64 | GSM8K | vs stock skip0 (95% CI) | lm_eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock_skip0 | Qwen2.5-7B | fp8 + skip 0, stock | ROCM_ATTN | LBHNC | 1 | 6,146,048 | 63.39 [63.36/63.42] | 1513 | 0.916 | - | 0.7271 |
| patched_skip0 | Qwen2.5-7B | fp8 + skip 0, patched | ROCM_ATTN | LBHNC | 0 | 6,115,328 | 4.64 [4.65/4.63] | 1656 | 0.911 | -0.005 (-0.016, +0.006) | 0.7309 |
| stock_fp8 | Qwen2.5-7B | fp8, stock | ROCM_ATTN [kv_cache=fp8] | LHBNC | 0 | 6,332,416 | 4.69 [4.69/4.68] | - | - | - | - |
| patched_fp8 | Qwen2.5-7B | fp8, patched | ROCM_ATTN [kv_cache=fp8] | LHBNC | 0 | 6,332,416 | 4.70 [4.71/4.70] | - | - | - | - |
| aiter_skip0 | Qwen2.5-7B | fp8 + skip 0, ROCM_AITER_UNIFIED_ATTN (reference) | ROCM_AITER_UNIFIED_ATTN | LBHNC | 0 | 6,111,232 | 4.63 [4.63/4.63] | - | - | - | - |
| q3_stock_skip0 | Qwen3-8B | fp8 + skip 0, stock | ROCM_ATTN | LBHNC | 1 | 2,395,136 | 80.82 [80.82/80.82] | - | - | - | - |
| q3_patched_skip0 | Qwen3-8B | fp8 + skip 0, patched | ROCM_ATTN | LBHNC | 0 | 2,385,920 | 5.70 [5.71/5.70] | - | - | - | - |
| q3_stock_fp8 | Qwen3-8B | fp8, stock | ROCM_ATTN [kv_cache=fp8] | LHBNC | 0 | 2,451,456 | 5.75 [5.76/5.75] | - | - | - | - |

## Checks

- [x] patched probe: native decode kernel ran
- [x] new test FAILS on stock (shows the bug)
- [x] new test PASSES patched
- [x] whole test file patched: no new failures
- [x] patched skip0 TPOT within 1.25x of plain fp8
- [x] no fallback warning in patched skip0
- [x] GSM8K patched vs stock skip0: CI includes 0 and drop <= 0.02
- [x] plain fp8 not slower patched (<= 1.05x)

VERDICT: FIX WORKS: skip0 decode 63.39 -> 4.64 ms/token at 32K (plain fp8 4.69); accuracy and tests hold
