# vLLM PR #65820 (skip padding rows in dynamic per-tensor FP8 scale), MI300X re-test

- GPU: 1x AMD Instinct MI300X (gfx942), AMD Developer Cloud, 2026-12-14
- Stock: `vllm/vllm-openai-rocm:nightly`, vllm 0.35.0rc1.dev928+g44d15cc43
- PR build: PR head c0adfc0973 applied on that nightly, with `forward_native` rewritten from mask-multiply to
  `masked_fill` (`hotfix_forward_native.py`). The result is the same code as the later PR commit 22fabc075a
  (only the code comment differs). See `15_tree.diff`.
- Fuzzer (`invfuzz.py`): Qwen/Qwen2.5-7B-Instruct, `quantization=fp8` (online dynamic per-tensor), `model_impl=vllm`,
  default `VLLM_COMPILE` with `FULL_AND_PIECEWISE` HIP graphs, greedy 12 tokens, 8 usable probes.
  A probe fails a schedule when its output differs from its solo output.
- Note: on this nightly the registry maps `Qwen2ForCausalLM` to the Transformers modeling backend, so the log says
  "Using Transformers modeling backend" even with `model_impl=vllm`. The linear layers and FP8 quant are vLLM's.
- The `get_moe_padding_mask()` counter in the summary reads 0 calls because my wrapper only counted eager calls,
  and under VLLM_COMPILE the call is traced into the graph. It says nothing about the mask.
- A first attempt crashed inside my own counting wrapper (`str()` of a SymInt under Dynamo), not in vLLM;
  `15L.log` is the rerun with that fixed.
