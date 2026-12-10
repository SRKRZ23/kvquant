## 14: PR #73233 on one MI300X (gfx942), vllm 0.35.0rc1.dev597+g2ef14f90f

Checked on 1x MI300X (gfx942), `vllm/vllm-openai-rocm:nightly` (vllm 0.35.0rc1.dev597+g2ef14f90f), with this PR's `vllm/` diff applied to the installed package. The full model needs 8x MI300X, so the server check uses `--load-format dummy` and the first 2 layers (`--hf-overrides`), both `deepseek_sparse_attention` (HYV4FlashAttention). No accuracy claim from dummy weights.

| check | before this PR | with this PR |
|---|---|---|
| new/changed tests on gfx942 | 37 failed, 51 passed, 20 skipped, 11 warnings, 15 errors in 32.37s | 1 failed, 87 passed, 20 skipped, 3 warnings, 15 errors in 12.84s |
| server startup (`--kv-cache-dtype auto`) | RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} | RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| `--kv-cache-dtype fp8_ds_mla` | (not run) | RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |

Failures with this PR:

```
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_engram_fused_update - ...
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[fp8-0]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[fp8-1]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[fp8-37]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[bf16-0]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[bf16-1]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[bf16-37]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[fp8-uva-0]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[fp8-uva-1]
ERROR tests/kernels/test_hy_v4_flash_kernels.py::test_engram_layer_matches_reference[fp8-uva-37]
ERROR tests/models/hy_v4_flash/test_rocm_modules.py::test_compressed_indexer_matches_reference[h16-1d]
ERROR tests/models/hy_v4_flash/test_rocm_modules.py::test_compressed_indexer_matches_reference[h16-mrope-chunked]
ERROR tests/models/hy_v4_flash/test_rocm_modules.py::test_compressed_indexer_matches_reference[h4-mrope]
ERROR tests/models/hy_v4_flash/test_rocm_modules.py::test_compressed_indexer_matches_reference[h4-1d-chunked]
ERROR tests/models/hy_v4_flash/test_rocm_modules.py::test_compressed_indexer_cuda_graph_replay
ERROR tests/models/hy_v4_flash/test_rocm_modules.py::test_compressed_indexer_without_tokens_returns_dead_rows
```

Failures before this PR (52):

```
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_engram_fused_update - ...
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-bf16-0]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-bf16-1]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-bf16-37]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-bf16-1024]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-strided_fp32-0]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-strided_fp32-1]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-strided_fp32-37]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[platform-strided_fp32-1024]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[e4m3fn-bf16-0]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[e4m3fn-bf16-1]
FAILED tests/kernels/test_hy_v4_flash_kernels.py::test_amd_fwht_quantize_matches_dense_hadamard[e4m3fn-bf16-37]
```

Not covered: full-model accuracy (needs 8x MI300X), MI325X, per-layer KV caches above 4 GiB (ROCm/aiter#6277).
