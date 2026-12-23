# 94 low-bit KV on head-128 Qwen2.5-7B-Instruct, 1x MI300X (gfx942)

0.36.0rc1.dev666+gc389fd6fa 2.14.0+rocm10.1.0

| arm | KV cache tokens | GSM8K (1319, greedy) | TPOT c1 32K (ms) | tok/s c64 2K | note |
|---|---|---|---|---|---|
| bf16 (30) | 3,166,208 | 0.9166 | 4.8 | 1,644.1 |  |
| fp8 (30) | 6,332,416 | 0.0591 | 4.7 | 1,700.4 |  |
| fp8_skip0 (30) | 6,146,048 | 0.9083 | 76.8 | 1,516.7 |  |
| tq4nc | 8,635,072 | 0.9113 | 19.4 | 1,138.3 |  |
| tq4nc_skipb | 8,635,072 | 0.9143 | 19.4 | 1,139.0 |  |
| tq3nc | 10,110,528 | 0.8931 | 22.1 | 973.5 |  |
| octave | - | - | - | - | SERVE FAILED: RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |

VERDICT tq4nc: KV tokens x2.73 vs bf16, GSM8K 0.911 vs bf16 0.917
