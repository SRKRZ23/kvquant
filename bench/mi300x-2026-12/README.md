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
| `48_owed_dev355/` | 2026-12-18: fp8 KV + skip layer 0 under load (64 x 2K): AITER unified 1868, stock ROCM_ATTN 1537, #75569 1671 tok/s; #75569 with `--block-size 32` keeps the HIP kernel (4.60 ms/token) | AMD forum t/11159, vllm-project/vllm#75569 |
| `49_census_dev355/` | 2026-12-18: 10 models x backends census, TPOT, GSM8K, J/token; 11 slow default picks, all ROCM_ATTN HIP-kernel skips | vllm-project/vllm#61433 |
| `50_sglang_census_v1.0.0/` | 2026-12-18: SGLang 1.0.0 census, same models; Phi-3-mini incoherent on aiter | SGLang issue |
| `51_fastpath_guard_dev355/` | 2026-12-18: logging why the ROCm custom paged attention kernel is skipped: 6/6 causes, +0.0% overhead | vLLM PR |
| `55_prefill_budget_dev355/` | 2026-12-18: per-request prefill budget and async scheduling at 4 req/min, 128K | Medium (TechFlows) |
| `56_splitkv_dev409/` | 2026-12-19: split-KV (flash-decoding) for the ROCM_ATTN Triton fallback decode: 90-shape kernel search, 5 models end to end vs stock and AITER unified, GSM8K 250, J/token | vllm-project/vllm#53384 |
| `57_sglang_v1.0.1/` | 2026-12-19: SGLang 1.0.1 recheck, Phi-3-mini on aiter still incoherent (GSM8K 0.016, 0.004 with CUDA graphs off) vs triton 0.864; check_env | sgl-project/sglang#59561 |
| `69_pr70448_dev409/` | 2026-12-19: vLLM PR #70448 on gfx942: before the patch the sparse-indexer model exits at startup, after it serves with AITER on and off (Mistral-Large-4 dummy weights, 2 layers, 8k ctx, unit tests before/after) | vllm-project/vllm#70448 |
| `70_readiness_dev409/` | 2026-12-19: MI300X readiness gate on nightly 0.36.0rc1.dev409: 36 serving cells (6 models x attention backends x bf16 / fp8 KV / ngram spec decode), GSM8K 500, TPOT c1, throughput c32, prefix-cache repeat, needle; 27 of 71 MI300 CI shards; backend picks from the server logs (`70_backend_picks.txt`) | vllm-project/vllm#61433 |
| `80_prcheck_dev409/` | 2026-12-19: PR tests before/after on gfx942 for #74524 (with an fp8_mqa_logits microbench, `bench_74524.py`) and #75553 | vllm-project/vllm#74524, #75553 |
| `81_bnb_nf4_gfx942/` | 2026-12-19: bitsandbytes NF4/FP4 Linear4bit on MI300X, 1728 cases per arm, 0.50.2 and 0.51.0: no reproduction of #2160 on gfx942 | bitsandbytes-foundation/bitsandbytes#2160 |
| `89_dsv2_fp8kv_dev432/` | 2026-12-21: DeepSeek-V2-Lite-Chat fp8 vs bf16 KV, GSM8K 1,319 x 3 runs per cell on TRITON_MLA and ROCM_AITER_MLA, paired bootstrap CI: no significant drop (-1.11 pp [-2.55, +0.33] and +0.40 pp [-1.16, +1.90]); the -4.2 pp in 70 was one run of 500 | AMD dev community t/11163 |
| `90_pr70443_longprefill_dev432/` | 2026-12-21: vLLM PRs #70448 + #70443 on gfx942, Mistral-Large-4 dummy weights (2 layers), prompts of 4.5K/16K/32K tokens with AITER off/on: no OOM in any arm, 32K request 0.98 s with #70448 alone vs 0.42 s with both | vllm-project/vllm#70443 |
| `80_prcheck_dev432/` | 2026-12-21: PR tests before/after on gfx942 for #70443 and #74310, with a Qwen2.5-7B serve bench for #74310 (backend ROCM_ATTN -> ROCM_AITER_FA, throughput unchanged) | vllm-project/vllm#70443, #74310 |
| `88_aiter_int32_dev432/` | 2026-12-21: AITER standalone repros on MI300X: Triton rope_cached_thd_positions_offsets_2c_fwd_inplace and gemm_a8w8_blockscale memory-fault exactly above 2^31 elements (bpreshuffle variant fine); topk_softmax_asm aborts the process for 10/12 configs | ROCm/aiter |
| `92_sglang60280_e712d7c/` | 2026-12-23: SGLang PR #60280 (aiter decode routes head dims not a multiple of 64 to unified_attention) on MI300X, sglang 1.0.1 ROCm image, GSM8K first 250 zero-shot greedy, all answers kept: Phi-3-mini aiter 1 -> 218/250 (triton 220), Phi-2 aiter 6 -> 17/250 (triton 15), Qwen2.5-7B aiter with PR 228/250; PR unit test 8 passed | sgl-project/sglang#60280, #59561 |
| `93_prcheck_dev666/` | 2026-12-23: the new tests of open vLLM ROCm PRs on gfx942, nightly 0.36.0rc1.dev666+gc389fd6fa, stock vs PR (the PR's vllm/ diff applied to the installed package; prebuilt .co files fetched from the PR head). Stock fails, PR passes: #76953, #76867, #76958, #76830. Green with the PR: #75045, #75891, #75734, #76998, #76957, #70309, #77070 | vllm-project/vllm (PRs listed) |
| `91pm_pr65820_merged_dev666/` | 2026-12-23: vLLM #65820 after merge (squash 1962218ab4), nightly 0.36.0rc1.dev666 on MI300X: tests/kernels/quantization/test_fp8_quant.py (incl. the merged padding-rows test) + test_91_hip.py (forward_hip per-tensor, AITER off/on): 251 passed | vllm-project/vllm#65820 |

Notes:
- `10_fp8_plain_*` files were produced by a run labelled `fp8skip0` whose skip-layers flag was not applied
  (see `non-default args` in `10_fp8_plain.server.log`: `kv_cache_dtype: fp8`, no skip layers). They are plain fp8
  and are used as such. The real skip-layers run is `10s_fp8skip0real_*`.
- Bench shapes: 32K single request = 32,000 input / 256 output tokens, 3 prompts; 2K x 64 = 2,048 / 128, 256 prompts;
  8K x 16 = 8,000 / 256, 64 prompts; 07 = (context - 2,048) input / 256 output, 2 prompts at concurrency 1, 8 at 8.
