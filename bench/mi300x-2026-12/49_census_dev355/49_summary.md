# ROCm Fast-Path Census, vLLM on MI300X (0.36.0rc1.dev355+gbbeefbde4 2.14.0+rocm10.1.0)

Cells: 83 (15 same as auto, 1 failed to serve). Guard patch: applied. Slow = auto TPOT >= 1.25x the best backend that kept GSM8K accuracy.

## Findings: the default pick is slow

| group | auto picked | auto TPOT ms | best backend | best TPOT ms | x | J/token auto/best | GSM8K auto/best | HIP fallback in auto | expected reasons |
|---|---|---|---|---|---|---|---|---|---|
| ministral.fp8 (fp8 KV) | ROCM_ATTN | 43.50 | ROCM_AITER_UNIFIED_ATTN | 5.06 | 8.61 | 18.554/7.242 | -/- | yes (triton_fallback) | sliding window |
| qwen25.fp8skip0 (fp8 KV, layer 0 bf16) | ROCM_ATTN | 33.71 | ROCM_AITER_UNIFIED_ATTN | 4.37 | 7.72 | 14.421/6.501 | 0.912/0.920 | yes (triton_fallback) | padded KV blocks (skip layers), fixed by #75569 at the default block size |
| qwen3.spec (ngram spec decode (3 tokens)) | ROCM_ATTN | 17.10 | TRITON_ATTN | 2.25 | 7.6 | 11.073/9.867 | 0.960/0.964 | no (triton_fallback) | multi-token verify queries (spec decode) |
| ministral.base (defaults) | ROCM_ATTN | 35.87 | ROCM_AITER_UNIFIED_ATTN | 5.42 | 6.61 | 16.857/7.379 | -/- | yes (triton_fallback) | sliding window |
| qwen3.bs64 (--block-size 64) | ROCM_ATTN | 33.77 | ROCM_AITER_UNIFIED_ATTN | 5.55 | 6.09 | 16.491/7.478 | 0.964/0.960 | yes (triton_fallback) | block size 64 |
| qwen25.bs64 (--block-size 64) | ROCM_ATTN | 26.72 | ROCM_AITER_UNIFIED_ATTN | 4.49 | 5.95 | 12.512/6.149 | 0.920/0.920 | yes (triton_fallback) | block size 64 |
| phi3mini.base (defaults) | ROCM_ATTN | 8.04 | TRITON_ATTN | 3.03 | 2.65 | 4.116/2.603 | 0.872/0.872 | yes | sliding window; head size 96 |
| graniteh.fp8 (fp8 KV) | MAMBA2_ATTN/ROCM_ATTN | 8.28 | ROCM_AITER_UNIFIED_ATTN | 3.17 | 2.61 | 3.661/2.166 | 0.884/0.900 | yes | hybrid page (block enlarged to the mamba page) |
| phi2.base (defaults) | ROCM_ATTN | 6.26 | ROCM_AITER_UNIFIED_ATTN | 2.54 | 2.46 | 2.788/1.859 | 0.080/0.068 | yes | head size 80 |
| graniteh.base (defaults) | MAMBA2_ATTN/ROCM_ATTN | 7.40 | ROCM_AITER_UNIFIED_ATTN | 3.22 | 2.3 | 3.392/2.385 | 0.888/0.880 | yes | hybrid page (block enlarged to the mamba page) |
| olmo3.base (defaults) | ROCM_ATTN | 12.11 | ROCM_AITER_UNIFIED_ATTN | 5.51 | 2.2 | 10.136/6.676 | 0.880/0.904 | yes | sliding window |

## ROCM_ATTN skipped its HIP kernel (Triton fallback logged)

| group | expected (from config) | guard reasons (from the log) |
|---|---|---|
| graniteh.base | hybrid page (block enlarged to the mamba page) | KV cache blocks are not packed (padded or K/V interleaved); block size 400 (supported: 16, 32); block size 400 is not a power of 2 |
| graniteh.fp8 | hybrid page (block enlarged to the mamba page) | KV cache blocks are not packed (padded or K/V interleaved); block size 800 (supported: 16, 32); block size 800 is not a power of 2 |
| ministral.base | sliding window | sliding window |
| ministral.fp8 | sliding window | sliding window |
| olmo3.base | sliding window | sliding window |
| phi2.base | head size 80 | head size 80 (supported: 64, 128) |
| phi3mini.base | sliding window; head size 96 | head size 96 (supported: 64, 128); sliding window |
| qwen25.bs64 | block size 64 | block size 64 (supported: 16, 32) |
| qwen25.fp8skip0 | padded KV blocks (skip layers), fixed by #75569 at the default block size | KV cache blocks are not packed (padded or K/V interleaved) |
| qwen3.bs64 | block size 64 | block size 64 (supported: 16, 32) |

## Capacity and energy (auto cells)

Idle board power: 143.4 W (sysfs:/sys/class/drm/card1/device/hwmon/hwmon0/power1_input). J/token = board energy during the bench / output tokens (includes idle draw).

| model | config | KV cache tokens | max concurrency at max-model-len | TPOT 16K ms | GSM8K | needles 18K | J/token |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | --block-size 64 | 3,182,592 | 155.4x at 20480 | 26.72 | 0.920 | - | 12.512 |
| Qwen/Qwen2.5-7B-Instruct | 4-bit KV (ultraquant_4bit) | 8,550,464 | 417.5x at 20480 | 9.70 | 0.904 | 19/20 (78/80 codes) | 8.727 |
| Qwen/Qwen2.5-7B-Instruct | defaults | 3,168,256 | 154.7x at 20480 | 4.52 | 0.920 | 20/20 (80/80 codes) | 6.952 |
| Qwen/Qwen2.5-7B-Instruct | fp8 KV | 6,336,512 | 309.4x at 20480 | 4.41 | 0.032 | 0/20 (1/80 codes) | 6.616 |
| Qwen/Qwen2.5-7B-Instruct | fp8 KV, layer 0 bf16 | 6,146,048 | 300.1x at 20480 | 33.71 | 0.912 | - | 14.421 |
| Qwen/Qwen3-8B | --block-size 64 | 1,230,848 | 60.1x at 20480 | 33.77 | 0.964 | - | 16.491 |
| Qwen/Qwen3-8B | defaults | 1,227,776 | 59.95x at 20480 | 5.47 | 0.960 | - | 8.466 |
| Qwen/Qwen3-8B | ngram spec decode (3 tokens) | 1,226,752 | 59.9x at 20480 | 17.10 | 0.960 | - | 11.073 |
| allenai/Olmo-3-7B-Instruct | defaults | 348,787 | 17.03x at 20480 | 12.11 | 0.880 | - | 10.136 |
| amd/Llama-3.3-70B-Instruct-FP8-KV | fp8 KV | 722,944 | 35.3x at 20480 | 20.63 | 0.960 | 20/20 (80/80 codes) | 35.832 |
| deepseek-ai/DeepSeek-V2-Lite-Chat | defaults | 5,244,672 | 256.09x at 20480 | 5.02 | 0.756 | - | 5.707 |
| ibm-granite/granite-4.0-h-tiny | defaults | 14,231,266 | 694.89x at 20480 | 7.40 | 0.888 | - | 3.392 |
| ibm-granite/granite-4.0-h-tiny | fp8 KV | 21,213,802 | 1035.83x at 20480 | 8.28 | 0.884 | - | 3.661 |
| microsoft/Phi-3-mini-4k-instruct | defaults | 485,176 | 118.45x at 4096 | 8.04 | 0.872 | - | 4.116 |
| microsoft/phi-2 | defaults | 591,872 | 289.0x at 2048 | 6.26 | 0.080 | - | 2.788 |
| mistralai/Ministral-8B-Instruct-2410 | defaults | 1,229,615 | 60.04x at 20480 | 35.87 | - | - | 16.857 |
| mistralai/Ministral-8B-Instruct-2410 | fp8 KV | 2,459,231 | 120.08x at 20480 | 43.50 | - | - | 18.554 |
| openai/gpt-oss-20b | defaults | 3,677,070 | 179.54x at 20480 | 3.87 | 0.928 | - | 5.288 |

## Failed to serve

- gptoss.base.ROCM_ATTN: RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}

## All cells

| cell | picked | TPOT ms | 2K x32 tok/s | J/token c1 | J/token c32 | GSM8K | fallback | guard reasons |
|---|---|---|---|---|---|---|---|---|
| dsv2lite.base.ROCM_AITER_MLA | ROCM_AITER_MLA | 4.57 | 2109 | 3.809 | 0.351 | 0.692 | 0 | - |
| dsv2lite.base.TRITON_MLA (=auto) | TRITON_MLA | 5.02 | 1379 | 5.707 | 0.491 | 0.756 | 0 | - |
| dsv2lite.base.auto | TRITON_MLA | 5.02 | 1379 | 5.707 | 0.491 | 0.756 | 0 | - |
| gptoss.base.ROCM_AITER_UNIFIED_ATTN (=auto) | ROCM_AITER_UNIFIED_ATTN | 3.87 | 1116 | 5.288 | 0.515 | 0.928 | 0 | - |
| gptoss.base.ROCM_ATTN | - | FAILED | - | - | - | - | 0 | - |
| gptoss.base.TRITON_ATTN | TRITON_ATTN | 3.97 | 1131 | 6.819 | 0.558 | 0.928 | 0 | - |
| gptoss.base.aiter_env | FLASH_ATTN | 2.99 | 1161 | 4.937 | 0.570 | 0.896 | 0 | - |
| gptoss.base.auto | ROCM_AITER_UNIFIED_ATTN | 3.87 | 1116 | 5.288 | 0.515 | 0.928 | 0 | - |
| graniteh.base.ROCM_AITER_UNIFIED_ATTN | MAMBA2_ATTN/ROCM_AITER_UNIFIED_ATTN | 3.22 | 1498 | 2.385 | 0.310 | 0.880 | 0 | - |
| graniteh.base.ROCM_ATTN | MAMBA2_ATTN/ROCM_ATTN | 7.40 | 2228 | 3.362 | 0.265 | 0.900 | 1 | KV cache blocks are not packed (padded or K/V interleaved); block size 400 (supported: 16, 32); block size 400 is not a power of 2 |
| graniteh.base.TRITON_ATTN | MAMBA2_ATTN/TRITON_ATTN | 3.22 | 2327 | 2.646 | 0.261 | 0.888 | 0 | - |
| graniteh.base.aiter_env | MAMBA2_ATTN/ROCM_ATTN | 7.44 | 2632 | 2.978 | 0.240 | 0.880 | 1 | KV cache blocks are not packed (padded or K/V interleaved); block size 400 (supported: 16, 32); block size 400 is not a power of 2 |
| graniteh.base.auto | MAMBA2_ATTN/ROCM_ATTN | 7.40 | 2147 | 3.392 | 0.266 | 0.888 | 1 | KV cache blocks are not packed (padded or K/V interleaved); block size 400 (supported: 16, 32); block size 400 is not a power of 2 |
| graniteh.fp8.ROCM_AITER_UNIFIED_ATTN | MAMBA2_ATTN/ROCM_AITER_UNIFIED_ATTN | 3.17 | 2000 | 2.166 | 0.269 | 0.900 | 0 | - |
| graniteh.fp8.ROCM_ATTN | MAMBA2_ATTN/ROCM_ATTN | 8.27 | 2244 | 3.597 | 0.266 | 0.888 | 1 | KV cache blocks are not packed (padded or K/V interleaved); block size 800 (supported: 16, 32); block size 800 is not a power of 2 |
| graniteh.fp8.TRITON_ATTN | MAMBA2_ATTN/TRITON_ATTN | 3.19 | 2376 | 2.751 | 0.258 | 0.888 | 0 | - |
| graniteh.fp8.aiter_env | MAMBA2_ATTN/ROCM_ATTN | 8.31 | 2529 | 3.417 | 0.244 | 0.904 | 1 | KV cache blocks are not packed (padded or K/V interleaved); block size 800 (supported: 16, 32); block size 800 is not a power of 2 |
| graniteh.fp8.auto | MAMBA2_ATTN/ROCM_ATTN | 8.28 | 2250 | 3.661 | 0.276 | 0.884 | 1 | KV cache blocks are not packed (padded or K/V interleaved); block size 800 (supported: 16, 32); block size 800 is not a power of 2 |
| llama70.fp8.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 20.46 | 276 | 34.660 | 2.406 | 0.960 | 0 | - |
| llama70.fp8.ROCM_ATTN (=auto) | ROCM_ATTN | 20.63 | 291 | 35.832 | 2.475 | 0.960 | 0 | - |
| llama70.fp8.auto | ROCM_ATTN | 20.63 | 291 | 35.832 | 2.475 | 0.960 | 0 | - |
| ministral.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.42 | 1104 | 7.379 | 0.588 | - | 0 | - |
| ministral.base.ROCM_ATTN (=auto) | ROCM_ATTN | 35.87 | 1049 | 16.857 | 0.691 | - | 1 | sliding window |
| ministral.base.TRITON_ATTN | TRITON_ATTN | 5.59 | 1067 | 12.921 | 0.701 | - | 0 | - |
| ministral.base.aiter_env | ROCM_ATTN | 35.84 | 1039 | 16.703 | 0.684 | - | 1 | sliding window |
| ministral.base.auto | ROCM_ATTN | 35.87 | 1049 | 16.857 | 0.691 | - | 1 | sliding window |
| ministral.fp8.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.06 | 1245 | 7.242 | 0.556 | - | 0 | - |
| ministral.fp8.ROCM_ATTN (=auto) | ROCM_ATTN | 43.50 | 1011 | 18.554 | 0.698 | - | 1 | sliding window |
| ministral.fp8.TRITON_ATTN | TRITON_ATTN | 5.26 | 1168 | 10.700 | 0.618 | - | 0 | - |
| ministral.fp8.aiter_env | ROCM_ATTN | 43.52 | 1026 | 18.679 | 0.686 | - | 1 | sliding window |
| ministral.fp8.auto | ROCM_ATTN | 43.50 | 1011 | 18.554 | 0.698 | - | 1 | sliding window |
| olmo3.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.51 | 1075 | 6.676 | 0.655 | 0.904 | 0 | - |
| olmo3.base.ROCM_ATTN (=auto) | ROCM_ATTN | 12.11 | 919 | 10.136 | 0.790 | 0.880 | 1 | sliding window |
| olmo3.base.TRITON_ATTN | TRITON_ATTN | 5.66 | 930 | 9.876 | 0.784 | 0.908 | 0 | - |
| olmo3.base.aiter_env | ROCM_ATTN | 12.19 | 915 | 10.431 | 0.795 | 0.888 | 1 | sliding window |
| olmo3.base.auto | ROCM_ATTN | 12.11 | 919 | 10.136 | 0.790 | 0.880 | 1 | sliding window |
| phi2.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 2.54 | 0 | 1.859 | - | 0.068 | 0 | - |
| phi2.base.ROCM_ATTN (=auto) | ROCM_ATTN | 6.26 | 0 | 2.788 | - | 0.080 | 1 | head size 80 (supported: 64, 128) |
| phi2.base.TRITON_ATTN | TRITON_ATTN | 2.58 | 0 | 1.545 | - | 0.080 | 0 | - |
| phi2.base.aiter_env | ROCM_ATTN | 6.28 | 0 | 2.849 | - | 0.072 | 1 | head size 80 (supported: 64, 128) |
| phi2.base.auto | ROCM_ATTN | 6.26 | 0 | 2.788 | - | 0.080 | 1 | head size 80 (supported: 64, 128) |
| phi3mini.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 3.04 | 1472 | 3.062 | 0.505 | 0.880 | 0 | - |
| phi3mini.base.ROCM_ATTN (=auto) | ROCM_ATTN | 8.04 | 1183 | 4.116 | 0.612 | 0.872 | 1 | head size 96 (supported: 64, 128); sliding window |
| phi3mini.base.TRITON_ATTN | TRITON_ATTN | 3.03 | 1223 | 2.603 | 0.592 | 0.872 | 0 | - |
| phi3mini.base.aiter_env | ROCM_ATTN | 8.02 | 1178 | 3.736 | 0.609 | 0.872 | 1 | head size 96 (supported: 64, 128); sliding window |
| phi3mini.base.auto | ROCM_ATTN | 8.04 | 1183 | 4.116 | 0.612 | 0.872 | 1 | head size 96 (supported: 64, 128); sliding window |
| qwen25.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 4.50 | 1360 | 6.236 | 0.462 | 0.928 | 0 | - |
| qwen25.base.ROCM_ATTN (=auto) | ROCM_ATTN | 4.52 | 1491 | 6.952 | 0.481 | 0.920 | 0 | - |
| qwen25.base.TRITON_ATTN | TRITON_ATTN | 4.71 | 1504 | 10.565 | 0.488 | 0.916 | 0 | - |
| qwen25.base.aiter_env | ROCM_ATTN | 4.52 | 1496 | 6.778 | 0.474 | 0.916 | 0 | - |
| qwen25.base.auto | ROCM_ATTN | 4.52 | 1491 | 6.952 | 0.481 | 0.920 | 0 | - |
| qwen25.bs64.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 4.49 | 1648 | 6.149 | 0.455 | 0.920 | 0 | - |
| qwen25.bs64.ROCM_ATTN (=auto) | ROCM_ATTN | 26.72 | 1353 | 12.512 | 0.511 | 0.920 | 1 | block size 64 (supported: 16, 32) |
| qwen25.bs64.TRITON_ATTN | TRITON_ATTN | 4.71 | 1492 | 9.848 | 0.490 | 0.920 | 0 | - |
| qwen25.bs64.aiter_env | ROCM_ATTN | 26.66 | 1356 | 13.369 | 0.511 | 0.920 | 1 | block size 64 (supported: 16, 32) |
| qwen25.bs64.auto | ROCM_ATTN | 26.72 | 1353 | 12.512 | 0.511 | 0.920 | 1 | block size 64 (supported: 16, 32) |
| qwen25.fp8.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 4.35 | 1415 | 6.834 | 0.473 | 0.036 | 0 | - |
| qwen25.fp8.ROCM_ATTN (=auto) | ROCM_ATTN | 4.41 | 1527 | 6.616 | 0.457 | 0.032 | 0 | - |
| qwen25.fp8.TRITON_ATTN | TRITON_ATTN | 4.42 | 1590 | 8.514 | 0.462 | 0.024 | 0 | - |
| qwen25.fp8.aiter_env | ROCM_ATTN | 4.42 | 1518 | 6.789 | 0.459 | 0.040 | 0 | - |
| qwen25.fp8.auto | ROCM_ATTN | 4.41 | 1527 | 6.616 | 0.457 | 0.032 | 0 | - |
| qwen25.fp8skip0.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 4.37 | 1157 | 6.501 | 0.500 | 0.920 | 0 | - |
| qwen25.fp8skip0.ROCM_ATTN (=auto) | ROCM_ATTN | 33.71 | 1304 | 14.421 | 0.540 | 0.912 | 2 | KV cache blocks are not packed (padded or K/V interleaved) |
| qwen25.fp8skip0.TRITON_ATTN | TRITON_ATTN | 4.44 | 1585 | 8.684 | 0.464 | 0.932 | 0 | - |
| qwen25.fp8skip0.aiter_env | ROCM_ATTN | 33.75 | 1299 | 14.490 | 0.538 | 0.916 | 2 | KV cache blocks are not packed (padded or K/V interleaved) |
| qwen25.fp8skip0.auto | ROCM_ATTN | 33.71 | 1304 | 14.421 | 0.540 | 0.912 | 2 | KV cache blocks are not packed (padded or K/V interleaved) |
| qwen25.uq4.TRITON_ATTN | TRITON_ATTN/ULTRAQUANT | 9.72 | 1037 | 9.006 | 0.547 | 0.908 | 0 | - |
| qwen25.uq4.auto | TRITON_ATTN/ULTRAQUANT | 9.70 | 1041 | 8.727 | 0.554 | 0.904 | 0 | - |
| qwen3.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.56 | 1094 | 7.561 | 0.600 | 0.956 | 0 | - |
| qwen3.base.ROCM_ATTN (=auto) | ROCM_ATTN | 5.47 | 1139 | 8.466 | 0.638 | 0.960 | 0 | - |
| qwen3.base.TRITON_ATTN | TRITON_ATTN | 5.71 | 1105 | 12.605 | 0.656 | 0.960 | 0 | - |
| qwen3.base.aiter_env | ROCM_ATTN | 5.43 | 1151 | 8.398 | 0.624 | 0.956 | 0 | - |
| qwen3.base.auto | ROCM_ATTN | 5.47 | 1139 | 8.466 | 0.638 | 0.960 | 0 | - |
| qwen3.bs64.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.55 | 1095 | 7.478 | 0.598 | 0.960 | 0 | - |
| qwen3.bs64.ROCM_ATTN (=auto) | ROCM_ATTN | 33.77 | 1065 | 16.491 | 0.669 | 0.964 | 1 | block size 64 (supported: 16, 32) |
| qwen3.bs64.TRITON_ATTN | TRITON_ATTN | 5.71 | 1104 | 12.819 | 0.668 | 0.960 | 0 | - |
| qwen3.bs64.aiter_env | ROCM_ATTN | 33.83 | 1069 | 16.518 | 0.681 | 0.968 | 1 | block size 64 (supported: 16, 32) |
| qwen3.bs64.auto | ROCM_ATTN | 33.77 | 1065 | 16.491 | 0.669 | 0.964 | 1 | block size 64 (supported: 16, 32) |
| qwen3.spec.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 2.32 | 1240 | 5.597 | 0.547 | 0.964 | 0 | - |
| qwen3.spec.ROCM_ATTN (=auto) | ROCM_ATTN | 17.10 | 421 | 11.073 | 1.755 | 0.960 | 0 | - |
| qwen3.spec.TRITON_ATTN | TRITON_ATTN | 2.25 | 1256 | 9.867 | 0.578 | 0.964 | 0 | - |
| qwen3.spec.aiter_env | ROCM_ATTN | 17.12 | 391 | 11.492 | 1.911 | 0.964 | 0 | - |
| qwen3.spec.auto | ROCM_ATTN | 17.10 | 421 | 11.073 | 1.755 | 0.960 | 0 | - |

VERDICT 49: 11 slow default picks (>= 1.25x); top: ministral.fp8 8.61x (ROCM_ATTN vs ROCM_AITER_UNIFIED_ATTN, 2.56x energy/token); 10 groups where ROCM_ATTN skips its HIP kernel; 1 cells failed to serve; guard: 10/10 fallbacks carry a reason
