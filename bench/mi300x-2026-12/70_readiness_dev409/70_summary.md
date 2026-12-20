# 70 MI300X (gfx942) readiness gate: vLLM 0.36.0rc1.dev409+g9192bb291 2.14.0+rocm10.1.0

VERDICT CI: 27 shards run (44 not run, budget), 10 with failures, 61 failed/error tests; MATRIX: 36 cells, 9 failing a gate

## How vLLM gates MI300 today (test-amd.yaml at this commit)

single-GPU MI300 jobs: 52 optional, 0 blocking; multi-GPU: 26 optional, 8 blocking (all families: {"gfx1151": {"single_optional": 6, "single_blocking": 0, "multi_optional": 0, "multi_blocking": 0}, "gfx1201": {"single_optional": 6, "single_blocking": 0, "multi_optional": 0, "multi_blocking": 0}, "mi250": {"single_optional": 11, "single_blocking": 0, "multi_optional": 1, "multi_blocking": 0}, "mi300": {"single_optional": 52, "single_blocking": 0, "multi_optional": 26, "multi_blocking": 8}, "mi355": {"single_optional": 99, "single_blocking": 0, "multi_optional": 56, "multi_blocking": 1}})

## A. vLLM's own single-GPU MI300 CI jobs, replayed

| shard | P | status | pass | fail | err | skip | wall min | capped | first failure |
|---|---|---|---|---|---|---|---|---|---|
| (MI300 DPX) Basic Models (Initialization) | 1 | FAIL | 8 | 3 | 0 | 1 | 3.8 |  | tests/models/test_initialization.py::test_can_initialize_small_subset[Llama4ForConditionalGeneration]  |
| (MI300 DPX) MoE Kernels Shard 0 | 1 | FAIL | 1510 | 1 | 0 | 699 | 9.3 |  | tests/kernels/moe/test_ocp_mx_moe.py::test_emulation_routed_dequant_moe_forward_is_bit_identical[topk_ids0-dtype0]  |
| (MI300 DPX) MoE Kernels Shard 1 | 1 | FAIL | 1582 | 2 | 0 | 724 | 9.5 |  | tests/kernels/moe/test_ocp_mx_moe.py::test_mxfp4_loading_and_execution_moe[model_case2]  |
| (MI300 DPX) MoE Kernels Shard 2 | 1 | FAIL | 1647 | 1 | 0 | 719 | 10.2 |  | tests/kernels/moe/test_ocp_mx_moe.py::test_emulation_activation_quant_dtype_is_dispatchable[w_mxfp4_a_mxfp6_e3m2]  |
| (MI300 DPX) MoE Kernels Shard 3 | 1 | FAIL | 1558 | 2 | 0 | 731 | 7.8 |  | tests/kernels/moe/test_ocp_mx_moe.py::test_mxfp4_loading_and_execution_moe[model_case3]  |
| (MI300 DPX) MoE Kernels Shard 4 | 1 | FAIL | 1593 | 1 | 0 | 674 | 6.5 |  | tests/kernels/moe/test_ocp_mx_moe.py::test_emulation_activation_quant_dtype_is_dispatchable[w_mxfp6_e3m2_a_mxfp6_e3m2]  |
| (MI300 DPX) Samplers | 1 | FAIL | 100 | 1 | 0 | 0 | 6.6 |  | tests/samplers/test_ignore_eos.py::test_ignore_eos[512-half-meta-llama/Llama-3.2-1B]  |
| (MI300 DPX) V1 Spec Decode Shard 0 | 1 | FAIL | 311 | 2 | 0 | 10 | 9.8 |  | tests/v1/spec_decode/test_acceptance_length.py::test_eagle3_acceptance_length[ROCM_AITER_FA-tp1-3-llama3-8b-eagle3]  |
| (MI300 DPX) V1 Spec Decode Shard 1 | 1 | FAIL | 324 | 6 | 0 | 10 | 11.0 |  | tests/v1/spec_decode/test_acceptance_length.py::test_eagle3_acceptance_length[auto-tp1-3-llama3-8b-eagle3]  |
| (MI300) V1 Engine | 1 | FAIL | 405 | 2 | 35 | 6 | 10.9 |  | tests/v1/engine/test_fast_incdec_prefix_err.py::test_fast_inc_detok_invalid_utf8_err_case  |
| (MI300) Attention Kernels Shard 0 | 1 | CAPPED | 695 | 0 | 0 | 517 | 12.0 | yes |   |
| (MI300) Attention Kernels Shard 1 | 1 | CAPPED | 713 | 0 | 0 | 664 | 12.0 | yes |   |
| (MI300) Core Operation Kernels Shard 0 | 1 | PASS | 1309 | 0 | 0 | 621 | 10.3 |  |   |
| (MI300) Core Operation Kernels Shard 1 | 1 | PASS | 1398 | 0 | 0 | 584 | 11.6 |  |   |
| (MI300) Core Operation Kernels Shard 2 | 1 | PASS | 1312 | 0 | 0 | 586 | 9.2 |  |   |
| (MI300) DeepSeek V2-Lite Prefetch Offload Accuracy | 1 | NO_TESTS | 0 | 0 | 0 | 0 | 2.5 |  |   |
| (MI300 DPX) Async Engine, Inputs, Utils, Worker | 1 | CAPPED | 571 | 1 | 0 | 0 | 12.0 | yes | tests/detokenizer/test_stop_strings.py::test_stop_strings OSError: Y... |
| (MI300 DPX) Batch Invariance | 1 | CAPPED | 570 | 0 | 0 | 126 | 12.0 | yes |   |
| (MI300 DPX) E2E Scheduling Accuracy | 1 | CAPPED | 0 | 0 | 0 | 0 | 12.0 | yes |   |
| (MI300 DPX) LM Eval Octave KV Cache | 1 | PASS | 3 | 0 | 0 | 0 | 6.7 |  |   |
| (MI300 DPX) LM Eval Small Models | 1 | CAPPED | 0 | 0 | 0 | 0 | 12.0 | yes |   |
| (MI300 DPX) LM Eval Small Models Harness | 1 | PASS | 6 | 0 | 0 | 0 | 7.0 |  |   |
| (MI300 DPX) Mamba Kernels | 1 | CAPPED | 676 | 0 | 0 | 116 | 12.0 | yes |   |
| (MI300 DPX) Quantized Fusions | 1 | PASS | 8 | 0 | 0 | 1 | 0.2 |  |   |
| (MI300) mHC Kernels | 1 | PASS | 127 | 0 | 0 | 340 | 1.0 |  |   |
| (MI300) Model Executor | 1 | CAPPED | 551 | 1 | 3 | 89 | 12.1 | yes | tests/model_executor/model_loader/tensorizer_loader/test_tensorizer.py::test_tensorize_vllm_model_shuts_down_engine[serialization_error2-ren |
| (MI300) Quantized Models | 1 | CAPPED | 39 | 0 | 0 | 21 | 12.0 | yes |   |

Not run (budget): (MI300) Multimodal Processor Shard 1, (MI300 DPX) Fusion E2E Quick, (MI300 DPX) Quantization Shard 3, (MI300) Multimodal Models (Standard) 3: llava + qwen2_vl, (MI300 DPX) E2E Scheduling, (MI300 DPX) Quantization Kernels Shard 2, (MI300 DPX) Quantization Kernels Shard 1, (MI300) Language Models (Extended Generation), (MI300) Multimodal Models (Extended Generation 2) Shard 2, (MI300 DPX) Entrypoints Unit, (MI300 DPX) Kimi K3, (MI300 DPX) vLLM IR, (MI300) Multimodal Models (Extended Generation 2) Shard 0, (MI300 DPX) Language Models (MTEB), (MI300 DPX) Quantization Kernels Shard 3, (MI300 DPX) Rust Frontend Tool Use, (MI300) PyTorch Fullgraph, (MI300) Multimodal Processor Shard 3, (MI300 DPX) Fusion E2E Config Sweep, (MI300) V1 Attention Shard 0, (MI300 DPX) CUDA Platform, (MI300 DPX) Rust Frontend Core Correctness, (MI300) Multimodal Models (Extended Generation 3), (MI300) Multimodal Processor Shard 0, (MI300) Multimodal Models (Extended Generation 2) Shard 1, (MI300) V1 Attention Shard 1, (MI300 DPX) MRCR Eval Small Models, (MI300 DPX) Basic Correctness Sleep Mode, (MI300 DPX) PyTorch Compilation, (MI300 DPX) Quantization Shard 2, (MI300) Multimodal Models (Extended Generation 2) Shard 3, (MI300 DPX) Rust Frontend Serve/Admin Coverage, (MI300 DPX) Entrypoints Integration (Multimodal), (MI300 DPX) Quantization Kernels Shard 5, (MI300 DPX) Entrypoints Integration (Responses API), (MI300) PyTorch Compilation Passes, (MI300 DPX) Quantization Shard 0, (MI300) Multimodal Processor Shard 2, (MI300 DPX) Quantization Shard 1, (MI300 DPX) Quantization Kernels Shard 0, (MI300 DPX) Step5 CSA Indexer, (MI300) FLA CDNA3 GDN Prefill Configs, (MI300 DPX) Rust Frontend OpenAI Coverage, (MI300 DPX) Quantization Kernels Shard 4

Top skip reasons on gfx942 (count of skipped tests):

- 871 x rocm_fp32_router_gemm requires ROCm gfx950
- 585 x This test is skipped on non-CUDA platform.
- 369 x Grouped gemm is not supported on this GPU type.
- 216 x Skip quantization test for non-quantized type
- 202 x tensor_descriptor.gather requires XPU or NVIDIA sm100+
- 194 x Skip for rocm
- 184 x TileLang MHC support required
- 156 x bfloat16 persistent_topk requires 128 KiB shared memory
- 149 x Requires deep_gemm kernels
- 144 x Humming requires CUDA
- 144 x DeepGemm kernels not available.
- 144 x Don't test blocking for non-quantized types.
- 120 x tensor_descriptor.gather requires XPU or NVIDIA Blackwell (sm100+); lowers to tile::gather4 (tcgen05/TMEM), which ptxas rejects on Hopper (sm90) and earlier
- 120 x routed_input_transform requires shared_experts
- 114 x This test requires CUDA

## B. Serving matrix

| cell | picked | TPOT c1 ms | c32 tok/s | GSM8K | vs ref (pp) | vs prev nightly | ident vs ref | batch-inv | cache-rep | needle | gates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dsv2lite.base.ROCM_AITER_MLA | ROCM_AITER_MLA | 4.53 | 2081 | 0.714 | -1.2 | gsm 3.2pp tpot -1% c32 -1% | 0.47 | 0.53 | 0.62 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:FAIL |
| dsv2lite.base.TRITON_MLA | - | - | - | - | - |  | - | - | - | - | DEDUP:dsv2lite.base.auto |
| dsv2lite.base.auto | TRITON_MLA | 5.00 | 1357 | 0.726 | - | gsm -2.4pp tpot -0% c32 -2% | - | 0.55 | 1.00 | 0.82 | ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS NEEDLE:PASS |
| dsv2lite.fp8.auto | TRITON_MLA | 5.10 | 1321 | 0.684 | -4.2 |  | 0.32 | 0.53 | 1.00 | 0.82 | ACC:FAIL CACHE:PASS NEEDLE:PASS |
| gptoss.base.TRITON_ATTN | TRITON_ATTN | 4.01 | 1120 | 0.914 | 2.0 | gsm 0.8pp tpot +1% c32 -1% | 0.94 | 0.89 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| gptoss.base.aiter_env | FLASH_ATTN | 3.01 | 1107 | 0.910 | 1.6 | gsm 3.6pp tpot +1% c32 -5% | 0.87 | 0.96 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| gptoss.base.auto | ROCM_AITER_UNIFIED_ATTN | 3.85 | 1140 | 0.894 | - | gsm -0.8pp tpot -0% c32 +2% | - | 0.92 | 1.00 | 0.10 | ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS NEEDLE:PASS |
| gptoss.fp8.auto | ROCM_AITER_UNIFIED_ATTN | 3.84 | 1157 | 0.912 | 1.8 |  | 0.85 | 0.87 | 1.00 | 0.05 | ACC:PASS CACHE:PASS NEEDLE:PASS |
| graniteh.base.auto | MAMBA2_ATTN,ROCM_ATTN | 7.38 | 2216 | 0.878 | - | gsm 0.4pp tpot -0% c32 +3% | - | 0.74 | 1.00 | 0.70 | ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS NEEDLE:PASS |
| graniteh.fp8.ROCM_AITER_UNIFIED_ATTN | MAMBA2_ATTN,ROCM_AITER_UNIFIED_ATTN | 3.17 | 1955 | 0.872 | -0.6 | gsm -1.6pp tpot -0% c32 -2% | 0.51 | 0.74 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| graniteh.fp8.auto | MAMBA2_ATTN,ROCM_ATTN | 8.24 | 2201 | 0.850 | -2.8 | gsm -1.6pp tpot -0% c32 -2% | 0.47 | 0.77 | 1.00 | 0.70 | ACC:WARN ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS NEEDLE:PASS |
| llama70.fp8.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 21.10 | 270 | 0.964 | 0.6 | gsm 0.8pp tpot +3% c32 -2% | 0.34 | 0.51 | 0.98 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| llama70.fp8.ROCM_ATTN | - | - | - | - | - |  | - | - | - | - | DEDUP:llama70.fp8.auto |
| llama70.fp8.auto | ROCM_ATTN | 21.34 | 279 | 0.958 | - | gsm -0.8pp tpot +4% c32 -4% | - | 0.53 | 0.68 | 1.00 | ACC_PREV:PASS PERF_PREV:PASS CACHE:FAIL NEEDLE:PASS |
| ministral.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.51 | 1079 | 0.890 | -0.2 | gsm 89.2pp tpot +2% c32 -2% | 0.81 | 0.94 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| ministral.base.auto | ROCM_ATTN | 35.96 | 1004 | 0.892 | - | gsm 89.6pp tpot +0% c32 -4% | - | 0.94 | 0.98 | 1.00 | ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS NEEDLE:PASS |
| ministral.fp8.auto | ROCM_ATTN | 43.62 | 984 | 0.888 | -0.4 | gsm 88.0pp tpot +0% c32 -3% | 0.62 | 0.87 | 0.94 | 1.00 | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS NEEDLE:PASS |
| qwen3.base.ROCM_AITER_FA | FLASH_ATTN | 5.62 | 1245 | 0.946 | 0.0 |  | 0.72 | 0.70 | 1.00 | - | ACC:PASS CACHE:PASS |
| qwen3.base.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.60 | 1066 | 0.948 | 0.2 | gsm 0.0pp tpot +1% c32 -3% | 0.85 | 0.85 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| qwen3.base.ROCM_ATTN | - | - | - | - | - |  | - | - | - | - | DEDUP:qwen3.base.auto |
| qwen3.base.TRITON_ATTN | TRITON_ATTN | 5.75 | 1064 | 0.952 | 0.6 | gsm 0.0pp tpot +1% c32 -4% | 0.77 | 0.81 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| qwen3.base.aiter_env | ROCM_ATTN | 5.52 | 1105 | 0.948 | 0.2 | gsm 0.4pp tpot +2% c32 -4% | 0.64 | 0.85 | 0.74 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:FAIL |
| qwen3.base.auto | ROCM_ATTN | 5.53 | 1104 | 0.946 | - | gsm -0.8pp tpot +1% c32 -3% | - | 0.83 | 0.77 | 0.17 | ACC_PREV:PASS PERF_PREV:PASS CACHE:FAIL NEEDLE:PASS |
| qwen3.fp8.ROCM_AITER_FA | FLASH_ATTN | 5.32 | 1307 | 0.942 | -0.4 |  | 0.45 | 0.68 | 1.00 | - | ACC:PASS CACHE:PASS |
| qwen3.fp8.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 5.18 | 1153 | 0.934 | -1.2 |  | 0.36 | 0.62 | 1.00 | - | ACC:PASS CACHE:PASS |
| qwen3.fp8.ROCM_ATTN | - | - | - | - | - |  | - | - | - | - | DEDUP:qwen3.fp8.auto |
| qwen3.fp8.TRITON_ATTN | TRITON_ATTN | 5.33 | 1158 | 0.936 | -1.0 |  | 0.38 | 0.62 | 1.00 | - | ACC:PASS CACHE:PASS |
| qwen3.fp8.aiter_env | ROCM_ATTN | 5.27 | 1164 | 0.938 | -0.8 |  | 0.49 | 0.72 | 0.77 | - | ACC:PASS CACHE:FAIL |
| qwen3.fp8.auto | ROCM_ATTN | 5.31 | 1144 | 0.942 | -0.4 |  | 0.51 | 0.77 | 0.79 | 0.33 | ACC:PASS CACHE:FAIL NEEDLE:PASS |
| qwen3.fp8spec.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 3.49 | 1245 | 0.932 | -1.4 |  | 0.36 | 0.51 | 1.00 | - | ACC:PASS CACHE:PASS |
| qwen3.fp8spec.auto | ROCM_ATTN | 18.96 | 379 | 0.954 | 0.8 |  | 0.49 | 0.77 | 0.79 | 0.33 | ACC:PASS CACHE:FAIL NEEDLE:PASS |
| qwen3.noprefix.auto | ROCM_ATTN | 5.54 | 1070 | 0.952 | 0.6 |  | 1.00 | 0.81 | 1.00 | - | ACC:PASS CACHE:PASS |
| qwen3.spec.ROCM_AITER_UNIFIED_ATTN | ROCM_AITER_UNIFIED_ATTN | 2.36 | 1226 | 0.948 | 0.2 | gsm -1.2pp tpot +1% c32 -1% | 0.85 | 0.85 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| qwen3.spec.ROCM_ATTN | - | - | - | - | - |  | - | - | - | - | DEDUP:qwen3.spec.auto |
| qwen3.spec.TRITON_ATTN | TRITON_ATTN | 2.28 | 1230 | 0.954 | 0.8 | gsm 0.4pp tpot +2% c32 -2% | 0.77 | 0.79 | 1.00 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:PASS |
| qwen3.spec.auto | ROCM_ATTN | 17.22 | 381 | 0.950 | 0.4 | gsm -0.4pp tpot +1% c32 -10% | 0.77 | 0.87 | 0.79 | - | ACC:PASS ACC_PREV:PASS PERF_PREV:PASS CACHE:FAIL |

Notes:
- graniteh.base.auto: 1 fallback warning(s); reasons: ['KV cache blocks are not packed (padded or K/V interleaved)', 'block size 400 (supported: 16, 32)', 'block size 400 is not a power of 2']
- graniteh.fp8.auto: 1 fallback warning(s); reasons: ['KV cache blocks are not packed (padded or K/V interleaved)', 'block size 800 (supported: 16, 32)', 'block size 800 is not a power of 2']
- ministral.base.auto: 1 fallback warning(s); reasons: ['sliding window']
- ministral.fp8.auto: 1 fallback warning(s); reasons: ['sliding window']
