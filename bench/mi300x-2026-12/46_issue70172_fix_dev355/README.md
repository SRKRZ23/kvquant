# 46: fix for vllm#70172 on MI300X (2026-12-18)

One MI300X (gfx942), `vllm/vllm-openai-rocm:nightly` = vLLM 0.36.0rc1.dev355+gbbeefbde4, torch 2.14.0+rocm10.1.0,
Python 3.14.10. Stock = the image as shipped; patched = the same image with `46_fix.diff` applied to the installed
`vllm/v1/attention/ops/chunked_prefill_paged_decode.py` (`scripts/patch_fallback.py`, reverted after each patched step).

Summary: `46_summary.md`. All checks pass.

| | stock | patched | plain fp8 |
|---|---|---|---|
| Qwen2.5-7B, fp8 KV + `--kv-cache-dtype-skip-layers 0`, TPOT 32K x1 | 63.39 ms | 4.64 ms | 4.69 ms |
| Qwen3-8B, same flags | 80.82 ms | 5.70 ms | 5.75 ms |
| lm_eval gsm8k 5-shot strict-match (Qwen2.5-7B) | 0.7271 | 0.7309 | |
| new test `test_paged_decode_padded_block_stride` | 16 failed | 16 passed | |

Files:
- `46_probe_*.json/.log`: in-process probe (cache shapes and strides per layer, native decode kernel call count,
  torch.profiler top kernels, 2 greedy texts). `*.run1.*` = first run, whose profiler prompt was 4097 tokens against a
  4096 limit (no profile); `46_reprobe.log` = the rerun used in the summary.
- `46_pytest_*.log`: PR test on stock and patched, the diagnostic test (`scripts/test_padded_layout.py`, counts native
  calls), and the whole `test_prefix_prefill.py` patched (`pr_test_prefix_prefill.py` = the PR branch's test file).
- `46_<arm>_*.json` (vllm bench serve), `46_<arm>.server.log`, `46_gsm_*.json` (chat GSM8K, 1,319), `46_lmeval_*`.
- `46_fallback.log`: the full run log.
