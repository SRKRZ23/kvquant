# MI300X runs, 2026-12-10

One AMD Instinct MI300X (gfx942) on AMD Developer Cloud. Image `vllm/vllm-openai-rocm:nightly`,
vllm 0.35.0rc1.dev597+g2ef14f90f, torch 2.14.0+rocm10.1.0. Benchmarks are `vllm bench serve` JSON
(random dataset). The effective server flags of every run are in its `*.server.log` (`non-default args:` line).

| folder | what | posted in |
|---|---|---|
| `07_longctx_kv/` | Qwen3-Coder-Next-FP8 at 64K-256K: capacity, needle retrieval, perplexity, throughput for bf16 / fp8 / TurboQuant 4-bit / int4 per-token-head KV, plus bf16 on `--attention-backend ROCM_AITER_UNIFIED_ATTN` (`07_auto_aiter_*`, `07c_*`). Summary: `07_summary.md` | AMD Developer Community, Vramkit topic |
| `09_pr68834/` | vLLM PR #68834 (grouped TurboQuant decode) on gfx942: 5 arms, GSM8K, batch-invariance check with and without the PR (`09_servecheck/`, `09_servecheck_stock/`). Summary: `09_summary.md` | vllm-project/vllm#68834 |
| `08_issue70172_aiter/` | Earlier run (2026-12-08, vllm 0.35.0rc1.dev376): Qwen2.5-7B fp8 KV with layers 0 1 26 27 skipped, default backend vs `--attention-backend ROCM_AITER_FA`, each with and without `--model-impl vllm`, plus bf16. Decode ms/token at 3.5K and 32K, 16 x 8K throughput, LongBench F1 (N=200 x 3). Own harness `vllm_bench.py`, results in `vllm_bench_nightly.json` | vllm-project/vllm#70172 |
| `10_issue70172/` | `--kv-cache-dtype-skip-layers` decode slowdown re-measured on 0.35 (`10s_fp8skip0real_*`), with bf16 (`10_auto_*`) and plain fp8 (`10_fp8_plain_*`) | vllm-project/vllm#70172 |
| `14_pr73233/` | vLLM PR #73233 (HY4 Flash on gfx942): pytest before/after, 2-layer dummy-weight server startup logs. Summary: `14_summary.md` | vllm-project/vllm#73233 |
| `16_dit_profile_notebook/` | Diffusion transformers on a free AMD One-Click notebook MI300X (torch 2.15+rocm10.2, diffusers 0.43): Wan2.1-T2V-1.3B and Qwen-Image stage times, attention-backend sweep with PSNR, kernel profile (GEMM vs attention share), torch.compile, Wan VAE fp32 vs bf16 decode. Summary: `16_dit_profile_notebook/README.md` | AMD Developer Community, Image Gen / Editing |
| `46_issue70172_fix_dev355/` | 2026-12-18, vLLM 0.36.0rc1.dev355, Python 3.14.10: fix for #70172 (native ROCm paged decode for padded/interleaved KV blocks). Stock vs patched: Qwen2.5-7B 63.39 -> 4.64 ms/token at 32K, Qwen3-8B 80.82 -> 5.70, GSM8K and lm_eval unchanged, PR test fails stock / passes patched. Summary: `46_summary.md` | vllm-project/vllm#75569, #70172 |
| `43c_tim_followup_dev355/` | 2026-12-18: follow-ups to the 43b arrival-rate sweep: prefill chunk size, other seeds, 512-token answers, fp8 KV on AITER unified, per-request pauses. Summary: `README.md` | Medium reply |
| `47_hybrid_block_fallback_dev355/` | 2026-12-18: Qwen3-Coder-Next-FP8 default backend (ROCM_ATTN, Triton fallback at attention block 576/1088) vs ROCM_AITER_UNIFIED_ATTN: 54-61 vs 7.3 ms/token at 32K | vllm-project/vllm#61433, #72679 |

Notes:
- `10_fp8_plain_*` files were produced by a run labelled `fp8skip0` whose skip-layers flag was not applied
  (see `non-default args` in `10_fp8_plain.server.log`: `kv_cache_dtype: fp8`, no skip layers). They are plain fp8
  and are used as such. The real skip-layers run is `10s_fp8skip0real_*`.
- Bench shapes: 32K single request = 32,000 input / 256 output tokens, 3 prompts; 2K x 64 = 2,048 / 128, 256 prompts;
  8K x 16 = 8,000 / 256, 64 prompts; 07 = (context - 2,048) input / 256 output, 2 prompts at concurrency 1, 8 at 8.
