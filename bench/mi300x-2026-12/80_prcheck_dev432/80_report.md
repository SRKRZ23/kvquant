# Idea 80: rocm-pr-check on one MI300X (gfx942)

Each open vLLM ROCm PR below was applied (its `vllm/` Python diff) to the installed nightly, its own changed/added tests were run before and after, and attention/kernel PRs got a short serve+bench or a kernel microbench. Nothing was posted; each section is a comment draft.

| PR | title | tested sha | verdict |
|---|---|---|---|
| #70443 | [ROCm][Perf] Add fused Triton BF16-WMMA fallback for rocm_fp8_mqa_logi | `157f34a315` | PASS: all selected PR tests pass on gfx942 after the patch |
| #74310 | [ROCm][Attention] Honor VLLM_ROCM_USE_AITER=1 by ranking ROCM_AITER_FA | `a4b13725d5` | PASS: all selected PR tests pass on gfx942 after the patch |

### MI300X (gfx942) check of vLLM PR #70443: [ROCm][Perf] Add fused Triton BF16-WMMA fallback for rocm_fp8_mqa_logits

Tested commit `157f34a315`. Only the PR's `vllm/` Python changes were applied to the installed nightly (1 files); the PR's own tests come from `tests/` at the same commit. One run on one GPU.

Environment: GPU: AMD Instinct MI300X VF (gfx942, 304 CUs, 192 GiB), 1 visible; torch: 2.14.0+rocm10.1.0 (HIP 7.16.26385); ROCm: ?; vLLM: 0.36.0rc1.dev432+g4e761c0cd (commit 4e761c0cd); AITER: 0.1.32; Triton: 3.8.0+git669b31ac.rocm10.1.0; Python: 3.14.10; Image: vllm/vllm-openai-rocm:nightly (sha256:0fad217c5f1e)
Touches ROCm paths: yes.

| PR test file (selection) | before (stock nightly) | after (nightly + PR) |
|---|---|---|
| `tests/kernels/attention/test_rocm_triton_attn_dsv4.py` `-k "test_fp8_mqa_logits_triton"` | 6 failed | 6 passed |

The PR's new tests fail before and pass after: `test_fp8_mqa_logits_triton`.

Harness note: the root `tests/conftest.py` at this commit does not import on the installed nightly, so a minimal stub conftest (markers + cleanup fixtures) was used for both runs; a fixture missing from the stub shows up as an error in both columns.

Installed nightly restored after the run: verified.

Not covered: other gfx9 SKUs (MI325X/MI355X), multi-GPU paths, full-model accuracy, and any head commit after the tested one.

VERDICT #70443: PASS: all selected PR tests pass on gfx942 after the patch

---

### MI300X (gfx942) check of vLLM PR #74310: [ROCm][Attention] Honor VLLM_ROCM_USE_AITER=1 by ranking ROCM_AITER_FA above ROCM_ATTN on CDNA 3/4

Tested commit `a4b13725d5`. Only the PR's `vllm/` Python changes were applied to the installed nightly (2 files); the PR's own tests come from `tests/` at the same commit. One run on one GPU.

Environment: GPU: AMD Instinct MI300X VF (gfx942, 304 CUs, 192 GiB), 1 visible; torch: 2.14.0+rocm10.1.0 (HIP 7.16.26385); ROCm: ?; vLLM: 0.36.0rc1.dev432+g4e761c0cd (commit 4e761c0cd); AITER: 0.1.32; Triton: 3.8.0+git669b31ac.rocm10.1.0; Python: 3.14.10; Image: vllm/vllm-openai-rocm:nightly (sha256:0fad217c5f1e)
Touches ROCm paths: yes.

| PR test file (selection) | before (stock nightly) | after (nightly + PR) |
|---|---|---|
| `tests/v1/attention/test_rocm_aiter_fa_drafter.py` (whole file) | 2 failed | 2 passed |
| `tests/v1/attention/test_rocm_attention_backends_selection.py` `-k "test_aiter_fa_priority_by_cdna_version or test_aiter_fa_rejected_head_size_falls_back_to_rocm_attn or test_aiter_unified_attention_capture_preserves_query_start_locations or test_standard_attention_backend_selection"` | 23 passed, 3 failed | 26 passed |

The PR's new tests fail before and pass after: `test_aiter_fa_priority_by_cdna_version`, `test_builder_sizes_workspace_from_kv_cache_spec`, `test_extend_forward_without_context_chunks`.

Harness note: the root `tests/conftest.py` at this commit does not import on the installed nightly, so a minimal stub conftest (markers + cleanup fixtures) was used for both runs; a fixture missing from the stub shows up as an error in both columns.

Serve + bench: `Qwen/Qwen2.5-7B-Instruct` with `VLLM_ROCM_USE_AITER=1`, `vllm bench serve` random 1024 in / 128 out, one run per point (expect a few % noise). Effective attention backend from the server log: before ROCM_ATTN; after ROCM_AITER_FA, rocm_segmented_attn_autotune.

| concurrency | out tok/s before | after | delta | median TPOT ms before / after | median TTFT ms before / after |
|---|---|---|---|---|---|
| 1 | 217.9 | 215.3 | -1.2% | 4.4 / 4.4 | 24.6 / 24.4 |
| 16 | 1898.1 | 1891.3 | -0.4% | 5.9 / 5.9 | 430.9 / 416.6 |

Installed nightly restored after the run: verified.

Not covered: other gfx9 SKUs (MI325X/MI355X), multi-GPU paths, full-model accuracy, and any head commit after the tested one.

VERDICT #74310: PASS: all selected PR tests pass on gfx942 after the patch

---

VERDICT 80: 2 PRs checked: 2 PASS, 0 FAIL, 0 CHECK, 0 NOT TESTED, 0 without PR tests
