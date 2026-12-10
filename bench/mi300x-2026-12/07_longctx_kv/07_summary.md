# 07: 128K-256K on one MI300X across KV-cache dtypes (Qwen3-Coder-Next-FP8, vLLM ROCm nightly)

## Capacity (from the vLLM server log)

| KV dtype | KV-cache tokens | max concurrent 256K requests (log) | 128K (tokens / 131072) | 64K (tokens / 65536) |
|---|---|---|---|---|
| auto | 4,028,561 | 15.37 | 30.7 | 61.5 |
| fp8 | 7,946,108 | 30.31 | 60.6 | 121.2 |
| int4_per_token_head | 14,803,310 | 56.47 | 112.9 | 225.9 |
| turboquant_4bit_nc | 14,901,125 | 56.84 | 113.7 | 227.4 |

_128K/64K columns are arithmetic (tokens / context), an upper bound; the 256K column is vLLM's own number._

## Accuracy: multi-key needle retrieval (fraction of 4 codes exactly right, mean over trials)

| KV dtype | 64K | 128K | 256K | errors |
|---|---|---|---|---|
| auto | 1.00 (n=10) | 1.00 (n=10) | 1.00 (n=10) | 0 |
| fp8 | 1.00 (n=10) | 1.00 (n=10) | 1.00 (n=10) | 0 |
| int4_per_token_head | 1.00 (n=10) | 1.00 (n=10) | 1.00 (n=10) | 0 |
| turboquant_4bit_nc | 1.00 (n=10) | 1.00 (n=10) | 1.00 (n=10) | 0 |

## Perplexity on identical real-text windows (Python stdlib source); whole window / last 4,096 tokens

| KV dtype | 64K | 128K | 256K |
|---|---|---|---|
| auto | 1.3097 / 1.7681 | 1.3026 / 1.4429 | 1.3012 / 1.2188 |
| fp8 | 1.3097 / 1.7661 | 1.3017 / 1.4449 | 1.3003 / 1.2223 |
| int4_per_token_head | 1.3152 / 1.7787 | 1.3059 / 1.4466 | 1.3056 / 1.2329 |
| turboquant_4bit_nc | 1.3117 / 1.7753 | 1.3027 / 1.4482 | 1.3029 / 1.2253 |

_Same windows for every dtype, so the difference to `auto` is the KV-cache quantization cost._

## Throughput: vllm bench serve, random input = ctx - 2048, output 256

| KV dtype | ctx | conc | done/sent | output tok/s | median TTFT s | median TPOT ms | goodput req/s (deadline met) |
|---|---|---|---|---|---|---|---|
| auto | 131072 | 1 | 2/2 | 3.3 | 17.2 | 233.6 | - |
| auto | 131072 | 8 | 8/8 | 6.4 | 76.7 | 935.2 | - |
| auto | 262144 | 1 | 2/2 | 1.6 | 45.8 | 462.7 | - |
| auto | 262144 | 8 | 8/8 | 2.2 | 300.5 | 2480.8 | - |
| fp8 | 131072 | 1 | 2/2 | 2.9 | 18.0 | 269.9 | - |
| fp8 | 131072 | 8 | 8/8 | 6.2 | 88.6 | 930.2 | - |
| fp8 | 262144 | 1 | 2/2 | 1.4 | 49.7 | 535.4 | - |
| fp8 | 262144 | 8 | 8/8 | 2.0 | 325.3 | 2658.1 | - |
| int4_per_token_head | 131072 | 1 | 2/2 | 4.8 | 48.7 | 16.4 | - |
| int4_per_token_head | 131072 | 8 | 8/8 | 6.9 | 122.5 | 688.4 | - |
| int4_per_token_head | 262144 | 1 | 2/2 | 1.8 | 139.2 | 20.4 | - |
| int4_per_token_head | 262144 | 8 | 8/8 | 2.4 | 352.3 | 1924.3 | - |
| turboquant_4bit_nc | 131072 | 1 | 2/2 | 13.1 | 8.8 | 41.9 | - |
| turboquant_4bit_nc | 131072 | 8 | 8/8 | 25.0 | 27.7 | 206.6 | - |
| turboquant_4bit_nc | 262144 | 1 | 2/2 | 6.6 | 19.3 | 75.7 | - |
| turboquant_4bit_nc | 262144 | 8 | 8/8 | 12.0 | 50.7 | 459.0 | - |

_Same fixed concurrency (offered load) for every dtype. Goodput counts requests that met the TTFT and TPOT deadline (defaults 60 s / 100 ms, `VZ_07_TTFT_MS` / `VZ_07_TPOT_MS`); max fit (capacity table) and a useful interactive limit answer different questions._

## Per-needle flips vs bf16 (`auto`), split by evidence position and context length

Same seed, so every dtype sees the same needles at the same depths. `lost` = bf16 found it, the quantized cache did not; `gained` = the reverse. Aggregate accuracy can hide flips that cancel out.

| KV dtype | ctx | position | needles | bf16 hits | lost | gained |
|---|---|---|---|---|---|---|
| fp8 | 64K | early | 14 | 14 | 0 | 0 |
| fp8 | 64K | middle | 17 | 17 | 0 | 0 |
| fp8 | 64K | late | 9 | 9 | 0 | 0 |
| fp8 | 128K | early | 14 | 14 | 0 | 0 |
| fp8 | 128K | middle | 17 | 17 | 0 | 0 |
| fp8 | 128K | late | 9 | 9 | 0 | 0 |
| fp8 | 256K | early | 14 | 14 | 0 | 0 |
| fp8 | 256K | middle | 17 | 17 | 0 | 0 |
| fp8 | 256K | late | 9 | 9 | 0 | 0 |
| int4_per_token_head | 64K | early | 14 | 14 | 0 | 0 |
| int4_per_token_head | 64K | middle | 17 | 17 | 0 | 0 |
| int4_per_token_head | 64K | late | 9 | 9 | 0 | 0 |
| int4_per_token_head | 128K | early | 14 | 14 | 0 | 0 |
| int4_per_token_head | 128K | middle | 17 | 17 | 0 | 0 |
| int4_per_token_head | 128K | late | 9 | 9 | 0 | 0 |
| int4_per_token_head | 256K | early | 14 | 14 | 0 | 0 |
| int4_per_token_head | 256K | middle | 17 | 17 | 0 | 0 |
| int4_per_token_head | 256K | late | 9 | 9 | 0 | 0 |
| turboquant_4bit_nc | 64K | early | 14 | 14 | 0 | 0 |
| turboquant_4bit_nc | 64K | middle | 17 | 17 | 0 | 0 |
| turboquant_4bit_nc | 64K | late | 9 | 9 | 0 | 0 |
| turboquant_4bit_nc | 128K | early | 14 | 14 | 0 | 0 |
| turboquant_4bit_nc | 128K | middle | 17 | 17 | 0 | 0 |
| turboquant_4bit_nc | 128K | late | 9 | 9 | 0 | 0 |
| turboquant_4bit_nc | 256K | early | 14 | 14 | 0 | 0 |
| turboquant_4bit_nc | 256K | middle | 17 | 17 | 0 | 0 |
| turboquant_4bit_nc | 256K | late | 9 | 9 | 0 | 0 |
