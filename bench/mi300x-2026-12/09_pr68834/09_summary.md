# 09: PR #68834 grouped TurboQuant decode on ROCm gfx942 (MI300X), Qwen2.5-7B-Instruct, turboquant_4bit_nc

Env: vllm 0.35.0rc1.dev597+g2ef14f90f torch 2.14.0+rocm10.1.0 gfx942 INSTALLED pr_rocm sha=8254a5105c23faa2d94f779e35ccf6ff3126bd2e(state=open,merged=None)  
PR head measured: `8254a5105c23faa2d94f779e35ccf6ff3126bd2e(state=open,merged=None)`

| arm | decode TPOT @32K, 1 stream (ms) | output tok/s @8K x16 | GSM8K strict / flexible |
|---|---|---|---|
| auto | 6.08 | 499 | 0.7961 / 0.8271 |
| stock | 20.45 | 361 | 0.7809 / 0.8234 |
| pr | 20.50 | 362 | 0.7847 / 0.8226 |
| pr_rocm | 14.53 | 617 | 0.7908 / 0.8279 |
| pr_rocm_tuned | 11.90 | 582 | 0.7938 / 0.8294 |

servecheck bf16 vs tq4 on pr_rocm_tuned: **FAIL** (see 09_servecheck/report.md)

Decode speedup vs stock TurboQuant: pr_rocm 1.41x, pr_rocm_tuned 1.72x
