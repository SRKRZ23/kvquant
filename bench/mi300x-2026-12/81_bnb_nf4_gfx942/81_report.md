# Idea 81: bitsandbytes#2160 (NF4 Linear4bit wrong on ROCm) on MI300X (gfx942)

Issue: RX 7900 XT (gfx1100), ROCm 7.2 host, torch 2.9.1+rocm6.4, bnb 0.50.2: `Linear4bit` NF4 rel err 0.97 vs bf16 (int8 0.014). Maintainer: likely #2087, fixed by #2089 (clang 19 turned the float DPP warp reduce of the fused SIMT 4-bit GEMM into int conversions; in 0.51.0). On ROCm bnb sends small batches to that kernel (gfx9: M <= 4, fp32 M <= 2).

Matrix per arm: NF4/FP4 x fp16/bf16/fp32 x blocksize 64/128/256 x double quant x (N, K) (2560, 5120) (256, 512) (4096, 4096) (768, 1000) x M 1, 2, 3, 4, 8, 16; reference = dequantize_4bit then fp32 matmul (isolates the GEMM). FAIL = rel err > 0.05 or non-finite.

| arm | stack | bnb | library | torch (HIP) | cases OK/WARN/FAIL/ERR | FAIL fused / dequant | worst rel err | issue repro nf4 (cs=1 / 0) | int8 | #2087 Linear4bit relL1 |
|---|---|---|---|---|---|---|---|---|---|---|
| A050 | vLLM nightly torch + prebuilt bnb library | 0.50.2 | libbitsandbytes_rocm715.so | 2.14.0+rocm10.1.0 (7.16.26385) | 864/0/0/0 | 0 / 0 | 0.003 | 0.092 / 0.092 | 0.013 | 0.089 |
| A051 | vLLM nightly torch + prebuilt bnb library (with #2089) | 0.51.0 | libbitsandbytes_rocm715.so | 2.14.0+rocm10.1.0 (7.16.26385) | 864/0/0/0 | 0 / 0 | 0.003 | 0.092 / 0.092 | 0.013 | 0.089 |

VERDICT DOES NOT REPRODUCE on gfx942: all 1728 cases within rel err 0.05 across arms A050, A051 (the issue's exact clang-19 rocm64 stack, arm B, did NOT run). It may be RDNA (gfx1100 SIMT/DPP path, #2087) or Windows/toolchain-specific per the issue thread.
