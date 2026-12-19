# 51: log why the ROCm custom paged attention kernel is skipped (2026-12-18)

vLLM 0.36.0rc1.dev355+gbbeefbde4 on one MI300X. `scripts/guard.patch` adds `rocm_custom_paged_attention_skip_reasons()`
and logs the reasons in the Triton fallback branch. Six known configs: the logged reason matches the expected cause in
6/6 (`51_summary.md`). Overhead on the fallback path (Qwen2.5-7B, `--block-size 64`, 16K x1, mean of 2 runs): 26.71 vs
26.70 ms/token.

`51_pytest.log` is the first run: 2 of 4 tests failed because `use_rocm_custom_paged_attention` is wrapped in
`@cache`, so the per-architecture monkeypatching got cached answers. The test in `scripts/` now clears that cache in an
autouse fixture; rerun on the same MI300X after the fix: 4 passed.
