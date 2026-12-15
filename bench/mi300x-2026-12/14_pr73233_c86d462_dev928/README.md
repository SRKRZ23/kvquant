# vLLM PR #73233 (HY V4 Flash on gfx942), re-check on one MI300X

- GPU: 1x AMD Instinct MI300X (gfx942), AMD Developer Cloud, 2026-12-14
- Image: `vllm/vllm-openai-rocm:nightly`, vllm 0.35.0rc1.dev928+g44d15cc43, torch 2.14.0+rocm10.1.0, HIP 7.16.26385
- PR head: c86d4629004e3a39b86f4ee5ec0509fa0741645e, PR `vllm/` diff applied to the installed package
- Server checks: `tencent/Hy4-flash`, `--load-format dummy --enforce-eager --language-model-only`, first 2 layers via `--hf-overrides` (`14_over.json`). Dummy weights: no accuracy claim.

| file | what |
|---|---|
| `14_pytest_before.txt` / `14_pytest_after.txt` | PR's new/changed test files, stock nightly vs with the PR |
| `14_before.server.log` | stock nightly: `NotImplementedError: Flash sparse MLA on ROCm requires gfx950` |
| `14_after.server.log` | with the PR, first attempt: stopped by my 25 min health timeout during an Inductor compile |
| `14_after_hang_pyspy.txt` | py-spy of that attempt (main thread in `HIPBackend.make_amdgcn`) |
| `14L.log`, `14L_after.server.log` | with the PR, retry with a longer timeout and `TORCHINDUCTOR_COMPILE_THREADS=16`: healthy after 1,520 s, py-spy at 0/600/1200 s inside the log |
| `14L_probe.txt` | two completions on the healthy server (5 and 4,401 prompt tokens, 8 output tokens each): both OK |
| `14_fp8dsmla.server.log` | with the PR, `--kv-cache-dtype fp8_ds_mla`: clean gfx950 error |
