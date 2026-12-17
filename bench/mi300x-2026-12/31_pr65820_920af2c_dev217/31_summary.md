# 15: PR #65820 (skip padding rows in dynamic per-tensor FP8 scale) re-test on MI300X

- stock: stock vllm 0.36.0rc1.dev217+g124544149; PR head 920af2c30f; build mode: pr_on_nightly_124544149
- forward_native form tested (masked_fill, see shangrilar 12-14): FORM masked_fill already in the PR tree, nothing to change
- build=yes in 170 s; built vllm 0.36.0rc1.dev217+g124544149.d20261217
- fuzzer model: Qwen/Qwen3-8B, online fp8 (`quantization=fp8`), full HIP graphs, 8 usable probes

| schedule | stock nightly | PR build |
|---|---|---|
| aged | 0/8 | 0/8 |
| cache_longer | 0/8 | 0/8 |
| cont_longer_t16 | 8/8 | 0/8 |
| cont_longer_t300 | 8/8 | 0/8 |
| hot_peers | 0/8 | 0/8 |
| pad_13 | 8/8 | 0/8 |
| pad_3 | 8/8 | 0/8 |
| pad_5 | 8/8 | 0/8 |
| pad_7 | 8/8 | 0/8 |
| solo | 0/8 | 0/8 |

get_moe_padding_mask(): stock 0 calls: 0 None, 0 tensor (0 with padding rows); PR build 0 calls: 0 None, 0 tensor (0 with padding rows)

VERDICT: FIXED on this path: padded schedules fail on stock and pass on the PR build
