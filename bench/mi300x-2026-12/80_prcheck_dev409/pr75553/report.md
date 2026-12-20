### MI300X (gfx942) check of vLLM PR #75553: [Bugfix][Attention] Guard all-`-inf` split reductions in `rocm_aiter_mla_merge` and `segmented_attention`

Tested commit `22e13c948e`. Only the PR's `vllm/` Python changes were applied to the installed nightly (2 files); the PR's own tests come from `tests/` at the same commit. One run on one GPU.

Environment: GPU: AMD Instinct MI300X VF (gfx942, 304 CUs, 192 GiB), 1 visible; torch: 2.14.0+rocm10.1.0 (HIP 7.16.26385); ROCm: ?; vLLM: 0.36.0rc1.dev409+g9192bb291 (commit 9192bb291); AITER: 0.1.32; Triton: 3.8.0+git669b31ac.rocm10.1.0; Python: 3.14.10; Image: vllm/vllm-openai-rocm:nightly (sha256:790e75b14185)
Touches ROCm paths: yes.

| PR test file (selection) | before (stock nightly) | after (nightly + PR) |
|---|---|---|
| `tests/kernels/attention/test_segmented_attention.py` `-k "test_segmented_attention_reduce_all_neginf_and_nan"` | 1 skipped | 1 skipped |
| `tests/v1/attention/test_rocm_aiter_mla_mtp_split.py` `-k "test_merge_mla_segments_triton_all_neginf_max"` | 1 failed | 1 passed |

The PR's new tests fail before and pass after: `test_merge_mla_segments_triton_all_neginf_max`.

Harness note: the root `tests/conftest.py` at this commit does not import on the installed nightly, so a minimal stub conftest (markers + cleanup fixtures) was used for both runs; a fixture missing from the stub shows up as an error in both columns.

Installed nightly restored after the run: verified.

Not covered: other gfx9 SKUs (MI325X/MI355X), multi-GPU paths, full-model accuracy, and any head commit after the tested one.

VERDICT #75553: PASS: all selected PR tests pass on gfx942 after the patch
