# kvquant

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24577797.svg)](https://doi.org/10.5281/zenodo.24577797)
[![PyPI](https://img.shields.io/pypi/v/kvquant-hf)](https://pypi.org/project/kvquant-hf/)

**int4 KV cache that held full-precision accuracy on LongBench — and fits ~3.7x more
concurrent long contexts on one GPU. Ships a guard that proves the quantization actually
happened, because most KV-quant snippets silently don't.**

```bash
pip install kvquant-hf
```

```python
from kvquant.live4 import make_live_int4
from transformers import DynamicCache
cache = make_live_int4(DynamicCache(config=model.config))   # cache now holds int4
out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
```

## The one number

`Qwen2.5-7B-Instruct`, LongBench (100 questions/task, contexts capped at 3,500 tokens),
one AMD Instinct MI300X. The stored KV cache is 4-bit; the prompt still attends to itself
in full precision during prefill. Measured **2026-12-03** on the current ROCm build
(torch 2.11.0, transformers 5.25.1):

| KV cache | multifieldqa_en | hotpotqa | 2wikimqa | concurrent 32k-token contexts on 1 GPU* |
|---|---|---|---|---|
| bf16 (baseline) | 0.488 | 0.405 | 0.406 | 83 |
| **kvquant live int4** | **0.499** | **0.418** | **0.408** | **312  (3.7x)** |

Accuracy held on all three tasks — int4 is level with or slightly above bf16 — while one
GPU holds **~3.7x** the long contexts. The same ~3.7x KV ratio applies at `Qwen2.5-72B`
(fewer absolute contexts because weights dominate one card). `*` the capacity column is
memory-budget arithmetic (`capacity.py`: KV bytes/token from the model config), not a
throughput benchmark; vLLM's own reported KV size measures an even more favorable 99 → 357.
Reproduce in one command: [`bench/mi300x-2026-11/kvq_long.py`](bench/mi300x-2026-11/).

**This is not "int4 is free everywhere."** It is one measured receipt on named models and
a named benchmark. Run the sweep on *your* model (one command below); architectures differ.

## Why you can trust the number: the silent-no-op guard

Most "quantize the KV cache" snippets mutate `cache.key_cache[i]`. On `transformers 5.x`
that is a **non-persisting compatibility accessor** — your edit is thrown away, the model
keeps using the original fp tensors, perplexity doesn't move, and nothing errors. The code
*looks* like it worked. kvquant mutates the real tensors (`cache.layers[i].keys` /
`.values`) and ships `doesitbite`, which **asserts the transform actually changed the
tensors** (and that a deliberately destructive int2 wrecks perplexity) — so a no-op raises
instead of printing a comfortable lie.

```python
from kvquant.doesitbite import bites
@bites()                      # raises AssertionError if the transform doesn't change its input
def my_quantizer(x): ...
```

## Reproduce it

```bash
pip install "kvquant-hf[bench]"
kvquant-bench --model google/gemma-3-270m-it      # quality sweep {fp,int8,int4,int2} on any model
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from kvquant import kv_ppl_sweep
m = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m-it")
t = AutoTokenizer.from_pretrained("google/gemma-3-270m-it")
print(kv_ppl_sweep(m, t))            # {None/8/4/2: {ppl, delta_pct, change}}
```

The MI300X LongBench + capacity receipt reproduces on a free AMD notebook / any ROCm or
CUDA GPU with the scripts in [`bench/mi300x-2026-11/`](bench/mi300x-2026-11/)
(`kvq_long.py` = int4-vs-bf16 LongBench F1; capacity math alongside). Don't run models on a
laptop CPU — use a GPU.

## Landed upstream from these measurements

- vLLM [#70169](https://github.com/vllm-project/vllm/pull/70169) — **merged** (UltraQuant int4 auto-selection on ROCm)
- vLLM [#70485](https://github.com/vllm-project/vllm/pull/70485) — prefix-prefill kernels skip empty query tiles, +26% requests/s on shared-prefix serving, bit-identical
- vLLM [#70486](https://github.com/vllm-project/vllm/pull/70486) — 64-segment split-K long-context test
- vLLM [#71531](https://github.com/vllm-project/vllm/issues/71531) — RFC: GQA-aware per-channel int4 decode kernel (code + CPU/GPU validation in [`vllm_integration/`](vllm_integration/))

---

## Also included (below the fold)

### int8 KV, the near-lossless default

`google/gemma-3-270m-it`, 300 tokens, per-channel symmetric int quant of K and V:

| KV cache | perplexity | Δ vs fp | note |
|---|---|---|---|
| fp (baseline) | 4.5479 | — | |
| **int8** | 4.5437 | **−0.09%** | within noise — effectively lossless |
| int4 | 4.7528 | +4.5% | visible on this tiny model; see the LongBench int4 result above on a real 7B |
| int2 | 982.76 | +21509% | breaks (this is the stress check) |

int8 K/V carries **half** the bytes of fp16 (a quarter of fp32). Run the sweep on *your*
model — numbers vary by architecture.

### Real memory, measured

`kvquant.compress_cache` stores a populated cache as int8 + a per-token fp16 scale and
reports the actual byte reduction:

```python
from kvquant import compress_cache
stores, report = compress_cache(past_key_values)
print(report)   # {'fp_bytes': 5_824_512, 'int8_bytes': 1_467_504, 'ratio': 3.97}
```

On the gemma cache above (158 tokens, 18 layers): **5,824,512 → 1,467,504 bytes = 3.97×
smaller vs fp32 (~2× vs fp16)**, ~2% per-tensor reconstruction error. Use it to compress a
cache for offload / serialization / holding an idle long context.

### Live int8 cache (holds int8 *during* generation)

`make_live_int8` converts a cache so every layer **stores** int8 + a per-token fp16 scale
and dequantizes on read inside attention:

```python
from kvquant import make_live_int8, held_bytes
past = None
for step in decode_loop:
    out = model(next_token, past_key_values=past, use_cache=True)
    past = make_live_int8(out.past_key_values)   # cache now holds int8
```

Measured on `gemma-3-270m-it` (300 tokens, autoregressive): perplexity **+0.74%**, cache
held as `torch.int8` and **3.97× smaller than fp32 (~2× vs fp16)**. It subclasses each
layer's own class, so sliding-window and other behaviours are preserved.

### Live int4 cache (the headline path)

```python
from kvquant.live4 import make_live_int4
cache = make_live_int4(DynamicCache(config=model.config))   # keys per channel (128-token groups), values per token
out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
```

The prompt attends to itself in full precision during prefill; only the stored copy is
4-bit. An experimental fused Triton decode kernel (`kvquant.fused4`) reads the packed codes
directly: per layer at 32k tokens 393 us vs 1,470 us for PyTorch bf16 SDPA, but it is still
slower than bf16 at short contexts and slower than a tuned serving kernel such as vLLM's.
Full results and the vLLM KV-dtype comparison on the same GPU (fp8 at default settings
halves Qwen2.5-7B's score; `--kv-cache-dtype-skip-layers 0` fixes it) are in
[`bench/mi300x-2026-11/`](bench/mi300x-2026-11/).

### More tools

- **`kvquant.doesitbite`** — `@bites` / `assert_bites` to catch transforms that silently
  do nothing (mis-targeted in-place edits, dead paths, clamps that never fire).
- **`kvquant.rankconf`** — confidence utilities for rank metrics (AURC/risk-coverage):
  `aurc`, `is_rank_noop` (any strictly-monotonic rescale is a no-op for a rank metric),
  and `agreement_confidence` (a stronger signal than a model's self-reported confidence).
- **`quantize_dequantize_outlier` + `effective_bits`** — int4 that keeps the few
  highest-magnitude key *channels* in full precision (naive int4 wastes its whole range on
  them). `effective_bits(4, 4, 64)` = **4.75 bits/elem** — report that, not a bare "int4".
  Validated offline on synthetic keys, incl. a **pre-vs-post-RoPE** test showing RoPE
  spreads the outliers, so you must validate on the post-RoPE keys the cache actually stores
  and budget more outlier channels for them. Real-model run:
  `examples/serving_cost/outlier_int4_kv.py`.

## Honest limitations (v0)

- Three fake-quant vs real-storage tools, clear jobs: `kv_ppl_sweep` / `quantize_cache`
  **fake-quantize** (quant→dequant) to measure the *quality* cost with the correct
  non-no-op hook; `compress_cache` / `Int8KVStore` do **real int8 storage** for a finished
  cache; `make_live_int8` / `make_live_int4` hold int8/int4 **during** generation.
- Outlier-aware int4 (`quantize_dequantize_outlier`) is **fake-quant for quality
  measurement** and validated offline.
- `kvquant.fused4` is experimental: ROCm/CUDA Triton only, faster than PyTorch bf16
  attention from ~16k tokens, slower below that.
- The headline LongBench int4 result is one receipt on Qwen2.5-7B/72B on an MI300X. Try it
  on your model and architecture and report back — especially GQA/MQA and sliding-window
  variants.

## Support

kvquant is free and MIT-licensed. If it saved you GPU memory or an afternoon of debugging,
a tip keeps the work going — no obligation.

- **GitHub Sponsors:** the ❤ Sponsor button above (once enabled)
- **BTC:** `bc1q9hm4upksmvkzhl8z3zvxgz94da358qfe3tred0`
- **ETH / Polygon / USDT (ERC-20):** `0xa9e3b63799f5E5cc6258042D45869a5a1d39F021`
- **USDT (TRC-20) / TRON:** `TUyNkMXme1CYAc1wZ8SZ64X9upBc9nwTZ5`
- **Solana:** `j8zZCsWwM8WmUZwMSDHikNuz6E49Vn8nwo9FMQnHSoW`

## License

MIT.

## Citation

Razikov, S. (2026). kvquant: tested KV-cache quantization for Hugging Face transformers, with MI300X serving benchmarks. Zenodo. https://doi.org/10.5281/zenodo.24577797
