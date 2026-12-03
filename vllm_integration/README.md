# vLLM integration: GQA-aware per-channel int4 decode (step 1)

Step 1 of `devcloud/.../INTEGRATION_PLAN.md`: a standalone Triton kernel in the style of
`vllm/v1/attention/ops/` that reads a 4-bit KV cache directly during decode and runs attention without
dequantizing the whole cache, keeping **per-channel key scales** (the quality lever on Qwen2.5) and per-token
value scales, on a **contiguous** layout. No vLLM paged wiring yet - that is step 2.

## Why
Measured on MI300X (RESULT_B1_2026-12-03.md, vLLM 0.35.0rc1 nightly): vLLM's own int4 decode is **3.26x-3.72x
slower than bf16** at 32k context, even though int4 KV gives ~2.7x the capacity. A GQA-aware per-channel int4
decode kernel removes that speed tax so int4 KV keeps its capacity win without the penalty. This module is the
design proof for that kernel, in vLLM's conventions, ready to become the first upstream PR / issue.

Honest framing: the reference implementation and correctness oracle is `kvquant.fused4`. This is NOT a claim that
the kernel beats vLLM's tuned bf16 decode; it closes the int4-vs-bf16 gap.

## Files
- `perchannel_int4_decode.py` - the module:
  - `_perchannel_int4_decode_kernel` (Triton): region A, GQA (R query heads per kv head, padded to RP>=16), BN=64
    tokens/block aligned to the key group, even/odd nibble split (`s = q_e.k_e^T + q_o.k_o^T`), online softmax,
    raw per-chunk partials.
  - `_perchannel_int4_tail_merge_kernel` (Triton): full-precision tail (key residual + new token) softmax, merged
    online with the region-A partials, normalized output. One program per (batch, kv-head).
  - `perchannel_int4_decode_torch(...)`: pure-torch reference of the SAME math on plain tensors (CPU-runnable).
  - `perchannel_int4_decode(...)`: dispatcher (Triton on CUDA/ROCm, torch on CPU).
  - Plain-tensor, explicit-stride signature (vLLM style) - takes tensors, not kvquant store objects, proving the
    layout is portable into vLLM.
- `test_perchannel_int4_decode.py` - correctness.

## Layout (contiguous, one store per (batch B, kv-head H), seq N a multiple of `group_size`)
- keys:   codes uint8 `[B,H,N,D//2]` (low nibble -> even dim 2j, high nibble -> odd 2j+1);
          scale/zero fp16 `[B,H,N//group,D]` per channel, one set per group.
- values: codes uint8 `[B,H,N,D//2]`; scale/zero fp16 `[B,H,N]` per token.
- tail:   key/value fp16 `[B,H,T,D]`, T<=128 (full-precision residual + new token).
- query:  `[B,Hq,D]`, Hq = H*R.

## What is validated
- **CPU, now (no GPU/Triton needed):** the torch reference is **bit-exact** (rel = 0.00e+00) against the proven
  `kvquant.fused4` oracle, using tensors extracted from a real `kvquant.live4` int4 store, across R in {2,4,7,8},
  D in {64,128}, nq in {0,128,256,384,512}, T in {1,5,17,33,65}, batch in {1,2}.
  Run: `python3 vllm_integration/test_perchannel_int4_decode.py`
- **GPU, pending a droplet:** the Triton kernel vs the torch reference (the test runs this arm automatically when
  CUDA/ROCm + Triton are present; skipped on macOS). Carry the gfx942 launch tuning (BLOCK_KV 64 / wave64) from
  the kvquant bench before quoting per-layer speed.

## Next (INTEGRATION_PLAN.md)
2. Paged-layout adapter: block_size=128 group alignment, block-table walk, write path.
3. Backend wiring in `triton_attn.py` + `rocm.py`; gate behind the same selection logic as UltraQuant (PR #70169).
4. Batch>1 + HIP-graph capture (most of the risk; separate PR).
5. End-to-end `vllm bench serve`: int4 decode ms/token vs bf16 at 32k + LongBench quality; ship only if int4
   decode approaches bf16 AND quality holds.
