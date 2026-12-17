# vLLM PR #73233 at a3f9c32, MI300X serve check (2026-12-17)

- GPU: one AMD Instinct MI300X (gfx942), AMD Developer Cloud.
- Image: `vllm/vllm-openai-rocm:nightly`, vLLM `0.36.0rc1.dev217+g124544149`, torch `2.14.0+rocm10.1.0`.
- PR files under `vllm/` at `a3f9c3266f` applied to the installed package (`32b_apply.txt`).
- Model: `tencent/Hy4-flash`, `--load-format dummy --enforce-eager --language-model-only`, first 2 layers via
  `--hf-overrides`, `--max-model-len 8192`. Dummy weights: no accuracy claim.
- Probes: one 5-token and one 4,401-token prompt, 8 output tokens each.
- Arms: `aiter_on` = `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`; `aiter_on_fp8ds` = same plus
  `--kv-cache-dtype fp8_ds_mla`; `aiter_off` = neither variable set.
- `32_*` files: the same arms at the previous head c86d462 on the same image, same day, for comparison
  (`aiter_off` was stopped at a 1,835 s cap).
