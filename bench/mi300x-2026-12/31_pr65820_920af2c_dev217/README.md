# vLLM PR #65820 at 920af2c30f, MI300X invariance fuzz on Qwen3-8B (2026-12-17)

- GPU: one AMD Instinct MI300X (gfx942), AMD Developer Cloud.
- Image: `vllm/vllm-openai-rocm:nightly`, vLLM `0.36.0rc1.dev217+g124544149`, torch `2.14.0+rocm10.1.0`.
- Stock: the image as shipped. PR build: PR head `920af2c30f` built on top of `124544149` (`31_build_*.txt`).
- Model: `Qwen/Qwen3-8B` (`Qwen3ForCausalLM`, native vLLM code), `quantization=fp8` (online dynamic per-tensor),
  `--model-impl vllm`, default compile with full HIP graphs. Linear layers: `ROCmFp8LinearKernel` (see `31_after_run.log`).
- Fuzzer: `invfuzz.py`. Greedy, 12 tokens, 8 probes per schedule. A probe fails a schedule when its output differs
  from the same prompt run alone. `pad_n` runs the probe next to n-1 long-running requests.
- `probe_run.py` wraps `get_moe_padding_mask()` to count calls. On this path every call happens inside the
  compiled graph (dynamo tracing), so it records 0 eager calls and `traced_calls_skipped: true`. It cannot see
  per-step return values; the fuzzer result is the evidence.

Result: `31_summary.md`. Padded and continuous schedules fail 8/8 on stock and 0/8 on the PR build.
