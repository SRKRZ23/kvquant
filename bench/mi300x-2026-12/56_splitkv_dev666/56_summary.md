# 56 end to end: ROCM_ATTN stock vs ROCM_ATTN + split-KV vs AITER unified

| group | c1 TPOT ms stock / split / aiter | c8 tok/s stock / split / aiter | c32 tok/s stock / split / aiter | GSM8K stock / split / aiter | J/tok c1 stock / split | split active lines |
|---|---|---|---|---|---|---:|
| ministral.fp8 | 51.70 / 6.46 / 5.07 | 280 / 442 / 488 | 1169 / 1308 / 1429 | 0.892 / 0.884 / 0.896 | 19.421 / 8.956 | 17 |
| phi3mini.base | 9.13 / 3.66 / 3.18 | 526 / 551 / 816 | 1159 / 1160 / 1444 | 0.880 / 0.884 / 0.868 | 3.915 / 2.413 | 6 |
| qwen3.bs64 | 41.00 / 6.38 / 5.60 | 314 / 448 / 411 | 1263 / 1298 / 1236 | 0.964 / 0.956 / 0.956 | 16.508 / 9.269 | 12 |
| graniteh.base | 8.77 / 3.70 / 3.62 | 774 / 890 / 705 | 2288 / 2352 / 1609 | 0.884 / 0.896 / 0.880 | 3.570 / 2.341 | 23 |
| olmo3.base | 13.73 / 6.21 / 5.57 | 319 / 362 / 400 | 1041 / 1044 / 1098 | 0.912 / 0.892 / 0.888 | 10.203 / 8.329 | 8 |

- ministral.fp8: split-KV c1 x8.01 vs stock; vs AITER 1.27x the TPOT; c32 tok/s 1.12x stock; GSM8K delta -0.008
- phi3mini.base: split-KV c1 x2.50 vs stock; vs AITER 1.15x the TPOT; c32 tok/s 1.00x stock; GSM8K delta 0.004
- qwen3.bs64: split-KV c1 x6.42 vs stock; vs AITER 1.14x the TPOT; c32 tok/s 1.03x stock; GSM8K delta -0.008
- graniteh.base: split-KV c1 x2.37 vs stock; vs AITER 1.02x the TPOT; c32 tok/s 1.03x stock; GSM8K delta 0.012
- olmo3.base: split-KV c1 x2.21 vs stock; vs AITER 1.11x the TPOT; c32 tok/s 1.00x stock; GSM8K delta -0.020

VERDICT e2e: split-KV c1 TPOT geomean x3.68 vs stock ROCM_ATTN over 5 groups; c32 tok/s vs stock min 1.00x
