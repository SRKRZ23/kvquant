# 56 end to end: ROCM_ATTN stock vs ROCM_ATTN + split-KV vs AITER unified

| group | c1 TPOT ms stock / split / aiter | c8 tok/s stock / split / aiter | c32 tok/s stock / split / aiter | GSM8K stock / split / aiter | J/tok c1 stock / split | split active lines |
|---|---|---|---|---|---|---:|
| ministral.fp8 | 43.57 / 6.13 / 5.08 | 305 / 447 / 499 | 1222 / 1313 / 1472 | 0.884 / 0.872 / 0.900 | 18.689 / 9.351 | 17 |
| phi3mini.base | 8.09 / 3.52 / 3.02 | 568 / 593 / 825 | 1187 / 1169 / 1458 | 0.880 / 0.880 / 0.868 | 4.142 / 2.706 | 6 |
| qwen3.bs64 | 33.86 / 6.23 / 5.66 | 344 / 448 / 434 | 1278 / 1303 / 1301 | 0.964 / 0.952 / 0.960 | 16.589 / 9.151 | 14 |
| graniteh.base | 7.40 / 3.28 / 3.26 | 804 / 889 / 692 | 2436 / 2483 / 1646 | 0.884 / 0.896 / 0.876 | 3.367 / 2.608 | 23 |
| olmo3.base | 12.12 / 5.91 / 5.57 | 331 / 366 / 400 | 1049 / 1051 / 1092 | 0.892 / 0.892 / 0.888 | 10.525 / 8.219 | 9 |

- ministral.fp8: split-KV c1 x7.11 vs stock; vs AITER 1.21x the TPOT; c32 tok/s 1.07x stock; GSM8K delta -0.012
- phi3mini.base: split-KV c1 x2.30 vs stock; vs AITER 1.17x the TPOT; c32 tok/s 0.98x stock; GSM8K delta 0.000
- qwen3.bs64: split-KV c1 x5.43 vs stock; vs AITER 1.10x the TPOT; c32 tok/s 1.02x stock; GSM8K delta -0.012
- graniteh.base: split-KV c1 x2.26 vs stock; vs AITER 1.00x the TPOT; c32 tok/s 1.02x stock; GSM8K delta 0.012
- olmo3.base: split-KV c1 x2.05 vs stock; vs AITER 1.06x the TPOT; c32 tok/s 1.00x stock; GSM8K delta 0.000

VERDICT e2e: split-KV c1 TPOT geomean x3.33 vs stock ROCM_ATTN over 5 groups; c32 tok/s vs stock min 0.98x
