# 69: PR #70448 on MI300X (gfx942)

Tested on one MI300X (vllm 0.36.0rc1.dev409+g9192bb291 torch 2.14.0+rocm10.1.0, gfx942), PR head `cf42e5a376` applied to the installed nightly. Mistral-Large-4-1T-A52B with dummy weights, first 2 layers (`--hf-overrides`), `--enforce-eager`, 8k context, so this checks that the sparse-indexer path starts and runs on gfx942, not output quality.

| step | result |
|---|---|
| new unit tests, before | ================= 2 failed, 3 deselected, 3 warnings in 5.40s ================== |
| serve, before (default) | exits at startup (`raise RuntimeError(`) |
| new unit tests, after | ================= 2 passed, 3 deselected, 3 warnings in 5.47s ================== |
| serve, after (default, AITER on) | starts, healthy; requests: both requests OK |
| serve, after, `VLLM_ROCM_USE_AITER=0` | starts, healthy; requests: both requests OK |

The second request is ~4.5k tokens, past the indexer top-k, so sparse selection runs.

VERDICT PR UNBLOCKS gfx942: before exits at startup; after starts, healthy; after AITER=0 starts, healthy
