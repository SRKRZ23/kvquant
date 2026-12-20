### MI300X (gfx942) check of vLLM PR #74524: [ROCm][Perf] gfx942: skip the out-of-window fill in FlyDSL fp8_mqa_logits

Tested commit `f97587cf19`. Only the PR's `vllm/` Python changes were applied to the installed nightly (1 files); the PR's own tests come from `tests/` at the same commit. One run on one GPU.

Environment: GPU: AMD Instinct MI300X VF (gfx942, 304 CUs, 192 GiB), 1 visible; torch: 2.14.0+rocm10.1.0 (HIP 7.16.26385); ROCm: ?; vLLM: 0.36.0rc1.dev409+g9192bb291 (commit 9192bb291); AITER: 0.1.32; Triton: 3.8.0+git669b31ac.rocm10.1.0; Python: 3.14.10; Image: vllm/vllm-openai-rocm:nightly (sha256:790e75b14185)
Touches ROCm paths: yes.

| PR test file (selection) | before (stock nightly) | after (nightly + PR) |
|---|---|---|
| `tests/v1/attention/test_rocm_aiter_mla_sparse.py` `-k "test_rocm_fp8_mqa_logits_gfx942_disables_clean_logits"` | 1 failed | 1 passed |

The PR's new tests fail before and pass after: `test_rocm_fp8_mqa_logits_gfx942_disables_clean_logits`.

Harness note: the root `tests/conftest.py` at this commit does not import on the installed nightly, so a minimal stub conftest (markers + cleanup fixtures) was used for both runs; a fixture missing from the stub shows up as an error in both columns.

Extra measurement (same script before and after):

- `1024x8192_causal`: before `direct_true_us=165.5 direct_false_us=162.3 speedup=1.019x wrapper_us=167.5 inwin_maxdiff=0`; after `direct_true_us=166.4 direct_false_us=162.6 speedup=1.024x wrapper_us=167.1 inwin_maxdiff=0`
- `1024x32768_causal`: before `direct_true_us=443.7 direct_false_us=436.7 speedup=1.016x wrapper_us=429.1 inwin_maxdiff=0`; after `direct_true_us=453.0 direct_false_us=439.8 speedup=1.030x wrapper_us=432.1 inwin_maxdiff=0`
- `1024x32768_4packed`: before `direct_true_us=195.4 direct_false_us=174.1 speedup=1.122x wrapper_us=193.0 inwin_maxdiff=0`; after `direct_true_us=196.0 direct_false_us=175.1 speedup=1.120x wrapper_us=177.9 inwin_maxdiff=0`
- `1024x65536_4packed`: before `direct_true_us=305.0 direct_false_us=272.0 speedup=1.121x wrapper_us=308.8 inwin_maxdiff=0`; after `direct_true_us=297.4 direct_false_us=272.2 speedup=1.093x wrapper_us=270.7 inwin_maxdiff=0`
- `2048x8192_8packed`: before `direct_true_us=100.4 direct_false_us=83.0 speedup=1.209x wrapper_us=97.8 inwin_maxdiff=0`; after `direct_true_us=109.9 direct_false_us=92.7 speedup=1.185x wrapper_us=96.0 inwin_maxdiff=0`
- `1024x131072_causal`: before `direct_true_us=1545.6 direct_false_us=1523.7 speedup=1.014x wrapper_us=1510.7 inwin_maxdiff=0`; after `direct_true_us=1546.5 direct_false_us=1520.9 speedup=1.017x wrapper_us=1521.7 inwin_maxdiff=0`

Installed nightly restored after the run: verified.

Not covered: other gfx9 SKUs (MI325X/MI355X), multi-GPU paths, full-model accuracy, and any head commit after the tested one.

VERDICT #74524: PASS: all selected PR tests pass on gfx942 after the patch
