# vllm#70172 follow-up: `--kv-cache-dtype-skip-layers 0` with explicit attention backends (MI300X, 2026-12-14)

- GPU: 1x MI300X (gfx942), image `vllm/vllm-openai-rocm:nightly`, vLLM 0.35.0rc1.dev928+g44d15cc43, torch 2.14.0+rocm10.1.0
- Model: Qwen/Qwen2.5-7B-Instruct (the log shows "Using Transformers modeling backend")
- Serve: `--max-model-len 32768 --enable-prefix-caching --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 0 --attention-backend <TRITON_ATTN | ROCM_AITER_UNIFIED_ATTN>`
- Cells (`vllm bench serve`, random dataset): warmup 512/32 x8 at concurrency 4; 1 request x 32,000 in / 256 out (3 prompts);
  64 concurrent x 2,048 in / 128 out (256 prompts). See bench_cells_from_topup3.sh.
- `*.fallback_count.txt` = count of "Cannot use ROCm custom paged attention" lines in the server log (0 in both runs).
- The default backend was NOT re-measured on this build (last measured on dev597: 78.31 ms/token at 32K, 1 request).
