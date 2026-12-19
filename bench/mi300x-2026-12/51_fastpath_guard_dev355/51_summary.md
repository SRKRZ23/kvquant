# 51 fastpath-guard validation

Unit test (skip reasons == predicate): 2 failed, 2 passed, 1 warning in 1.19s

| config (ROCM_ATTN) | served | logged reasons | expected | ok |
|---|---|---|---|---|
| q25_base | yes | none | no warning | yes |
| q25_bs64 | yes | block size 64 (supported: 16, 32) | block size 64 | yes |
| q25_skip0 | yes | KV cache blocks are not packed (padded or K/V interleaved) | not packed | yes |
| ministral | yes | sliding window | sliding window | yes |
| phi3mini | yes | sliding window; head size 96 (supported: 64, 128) | head size 96 | yes |
| graniteh | yes | block size 400 (supported: 16, 32); block size 400 is not a power of 2; KV cache blocks are not packed (padded or K/V interleaved) | any reason | yes |

Overhead on the fallback path (qwen25 --block-size 64, 16K x1, mean of 2 runs): guard 26.71 ms vs stock 26.7 ms (+0.0%)
Census (49): 22/22 fallback cells logged a reason

VERDICT 51: unit test 2 failed, 2 passed, 1 warning in 1.19s; known configs 6/6 correct; overhead +0.0%
