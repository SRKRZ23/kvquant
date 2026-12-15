# 15: PR #65820 (skip padding rows in dynamic per-tensor FP8 scale) re-test on MI300X

- stock: stock vllm 0.35.0rc1.dev928+g44d15cc43; PR head c0adfc0973; build mode: pr_on_nightly_44d15cc43
- forward_native form tested (masked_fill, see shangrilar 12-14): FORM mask_multiply found -> rewritten to masked_fill
- build=yes in 192 s; built vllm 0.35.0rc1.dev928+g44d15cc43.d20261214
- fuzzer model: Qwen/Qwen2.5-7B-Instruct, online fp8 (`quantization=fp8`), full HIP graphs, 8 usable probes

| schedule | stock nightly | PR build |
|---|---|---|
| aged | 0/8 | 0/8 |
| cache_longer | 0/8 | 0/8 |
| cont_longer_t16 | 3/8 | 0/8 |
| cont_longer_t300 | 5/8 | 0/8 |
| hot_peers | 0/8 | 0/8 |
| pad_13 | 8/8 | 0/8 |
| pad_3 | 5/8 | 0/8 |
| pad_5 | 4/8 | 0/8 |
| pad_7 | 8/8 | 0/8 |
| solo | 0/8 | 0/8 |

get_moe_padding_mask(): stock 0 calls: 0 None, 0 tensor (0 with padding rows); PR build 0 calls: 0 None, 0 tensor (0 with padding rows)

VERDICT: FIXED on this path: padded schedules fail on stock and pass on the PR build
