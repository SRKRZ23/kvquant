# 47: Qwen3-Next decode on ROCM_ATTN vs ROCM_AITER_UNIFIED_ATTN (2026-12-18)

vLLM 0.36.0rc1.dev355+gbbeefbde4 on one MI300X. `Qwen/Qwen3-Coder-Next-FP8`, `--max-model-len 65536
--enable-prefix-caching`, `vllm bench serve` random 32,768 in / 128 out, concurrency 1, 3 prompts, after a warm-up.
The hybrid page alignment sets the attention block to 576 (bf16 KV) or 1088 (fp8 KV); the ROCM_ATTN HIP kernel takes
16/32 only, so ROCM_ATTN decodes with the Triton `kernel_paged_attention_2d`. With no `--attention-backend`, the
selector picks ROCM_ATTN (`47_default_*.server.log`).

| KV | default (= ROCM_ATTN) | ROCM_ATTN | ROCM_AITER_UNIFIED_ATTN |
|---|---|---|---|
| bf16 | 54.08 ms/token | 54.04 | 7.28 |
| fp8 | 61.05 ms/token | 61.04 | 7.26 |

Log: `47_hybrid.log`; per-arm bench JSON and server logs. Scripts in `scripts/`.
