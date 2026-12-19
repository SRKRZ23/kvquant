# 48: skip-layers workaround under load, and #75569 with --block-size 32 (2026-12-18)

vLLM 0.36.0rc1.dev355+gbbeefbde4 on one MI300X (gfx942). `Qwen/Qwen2.5-7B-Instruct`, `--kv-cache-dtype fp8
--kv-cache-dtype-skip-layers 0`, `--max-model-len 32768 --enable-prefix-caching`. "patched" = the same image with
vllm-project/vllm#75569 applied.

| arm | TPOT 32K x1 (ms) | 2K x64 out tok/s | fallback warnings | attention block line |
|---|---|---|---|---|
| ROCM_ATTN, stock | 63.00 | 1537.1 | 1 | 32 |
| ROCM_AITER_UNIFIED_ATTN | 4.58 | 1868.3 | 0 | - |
| ROCM_ATTN, patched | 4.59 | 1671.2 | 0 | 32 |
| ROCM_ATTN, patched, `--block-size 32` | 4.60 | - | 0 | none |

With `--block-size 32` the server log shows `block_size: 32` in the non-default args, no "Setting attention block
size" line and no "Cannot use ROCm custom paged attention kernel" line: the quantized layers keep a 32-token block
and decode stays on the HIP kernel. Summary: `48_summary.md`; scripts in `scripts/`.
