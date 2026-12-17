# Qwen2.5-7B-Instruct with an FP8 KV cache on MI300X, data point for vLLM PR #63081 (2026-12-17)

- GPU: one AMD Instinct MI300X (gfx942), AMD Developer Cloud.
- Image: `vllm/vllm-openai-rocm:nightly`, vLLM `0.36.0rc1.dev217+g124544149`, torch `2.14.0+rocm10.1.0` (`30_versions.txt`).
- Model loads through the Transformers modeling backend on this build; attention `ROCM_ATTN` (see `*.server.log`).
- GSM8K test, all 1,319 questions, greedy, zero-shot chat, up to 768 tokens (`30_gsm_*.json`, per-sample results inside).
- Speed: `*_c1_32k.json` (one request, 32K prompt) and `*_c64_2k.json` (64 concurrent, 2K prompts).
- `release_0.32.1/`: the same GSM8K check on the release image (vLLM 0.32.1, native Qwen2 model code), 2026-12-14.

Summary: `30_summary.md`.
