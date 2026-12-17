# 45 attention isolation, Qwen3-Coder-Next-FP8, 128K input, 256 output, c1 x 2, one MI300X, same build

| arm | self-attn backend | linear | moe | TTFT s | ms/token | ITL p99 ms |
|---|---|---|---|---|---|---|
| default | ROCM_ATTN | TritonFp8BlockLinearKernel | TritonExperts | 14.7 | 191.5 | 192.1 |
| triton_attn | TRITON_ATTN | TritonFp8BlockLinearKernel | TritonExperts | 24.4 | 9.1 | 9.3 |
| aiter_attn | ROCM_AITER_UNIFIED_ATTN | TritonFp8BlockLinearKernel | TritonExperts | 10.0 | 8.0 | 8.1 |
| aiter_all | ROCM_AITER_UNIFIED_ATTN | AiterFp8BlockLinearKernel | AiterFp8BlockExperts | 10.2 | 6.2 | 6.3 |
