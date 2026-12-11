# Where the time goes in DiT inference on one MI300X (Wan2.1-T2V-1.3B, Qwen-Image), 2026-12-11

Hardware/software: free AMD One-Click notebook (FLUX.1-dev image, notebooks.amd.com), 1x AMD Instinct MI300X VF (gfx942),
torch 2.15.0+rocm10.2.0, diffusers 0.43.0, bf16, fixed prompt + seed. Cost $0. Run 08:02-08:18 UTC.

Files: `main/` = full run (`16_summary.md`, per-model JSON, `run.log`), `profile_fixed/` = profiler re-run with the
double-count fix + the Wan VAE dtype test, `img/` = sample frames. Scripts: `dit_bench.py` (`--selftest` runs without a GPU),
`nb_run.sh` (full run), `reprof.sh`, `vae16.py`.


## Headline numbers

| | Wan2.1-T2V-1.3B (video 480x832x33, 20 steps) | Qwen-Image (1024x1024, 12 steps) |
|---|---|---|
| total, eager native SDPA | 11.43 s | 4.92 s |
| median denoise step (CFG incl.) | 446.9 ms | 398.2 ms |
| stages: transformer / VAE decode / text enc / rest (s) | 8.89 / 2.33 / 0.05 / 0.16 | 4.77 / 0.08 / 0.05 / 0.02 |
| peak memory | 22.3 GB | 57.9 GB |
| torch.compile(transformer) step | 387.3 ms (-13.3%) | 344.4 ms (-13.5%) |
| torch.compile total / first-call compile | 10.13 s / 51.4 s | 4.28 s / 162.7 s |
| torch.compile PSNR vs eager | 34.4 dB | 34.7 dB |
| GPU time split (device kernels, window = 3 steps + one VAE decode; see per-step note below) | GEMM/conv 61.0%, attention 17.3%, other 21.7% | GEMM/conv 56.8%, attention 16.7%, other 26.4% |

Per denoise step (corrected 2026-12-11 after Sergey Aleksanyan's question on the forum): the profile window is 3 steps
plus one full VAE decode, which over-weights the VAE for Wan. Per step, attention is 213.6 ms of 446.9 ms = 48% for Wan
(about 4.3 s of the 11.43 s 20-step run = 37%, so a perfect attention kernel caps the end-to-end gain near 1.6x, about
1.9x on the transformer alone) and 73 ms of 398 ms = 18% for Qwen-Image (cap about 1.2x). So sparse attention is a real
lever for Wan already at 480x832x33; GEMMs dominate Qwen-Image. Assumes constant attention time per step (fixed shape).

## Attention backends (diffusers dispatcher), ms/step and PSNR vs native

| backend | Wan ms | Wan PSNR | Qwen ms | Qwen PSNR |
|---|---|---|---|---|
| native (default SDPA) | 446.3 | ref | 399.5 | ref |
| _native_flash | 445.8 | identical | 401.5 | identical |
| _native_efficient | 444.6 | identical | 403.3 | identical |
| _native_math | 2642.2 | 35.9 | 1122.7 | 30.8 |
| flex | 4356.5 | 36.3 | 1712.5 | 38.5 |
| aiter_fa2_hub | 448.1 | 20.9 | 404.2 | 30.7 |
| flash (flash-attn pkg) | not installed | - | not installed | - |

- Default PyTorch SDPA on ROCm already dispatches to AITER's `fmha_fwd_hd128_bf16` kernel (seen in the profile),
  so `aiter_fa2_hub` brings no speedup here.
- Wan + `aiter_fa2_hub` 20.9 dB: per-frame 20.6 / 21.1 / 22.3 dB (f0/f16/f32) vs math 30.7-37.4. Visual check
  (`img/wan_native_vs_aiter_f16.png`, left native, right aiter_fa2_hub): same scene, same quality, the fox is in a different pose = the 20-step sampling
  trajectory diverged; NOT image corruption. On Qwen-Image the same backend sits at the math-backend level (30.7 vs 30.8).
  Do not call it a bug without a per-layer attention-output diff.

## Top kernels (device kernels only, `profile_fixed/`)

Wan: CK grouped conv fwd 754 ms (20.4%), AITER fmha 594 (16.0%), CK grouped conv 579 (15.6%), hipBLASLt GEMM 265 (7.1%),
CK conv 211 (5.7%), ... `miopenSp3AsmConv_v30_3_1_gfx9_fp32` 104 (2.8%) = an fp32 conv path (the Wan VAE runs in fp32).
Qwen: hipBLASLt GEMM MT192x224 350 ms (26.6%) + 201 (15.3%), AITER fmha 210 (16.0%), elementwise / cat kernels after.

## Wan VAE decode dtype (measured, `profile_fixed/16_wan_vae_dtype.json`, `vae16.py`)

Same latents (20-step Wan run, 480x832x33), median of 3 decodes, PSNR vs the fp32 decode:

| VAE decode | s | PSNR vs fp32 |
|---|---|---|
| fp32 (diffusers' documented Wan setup) | 2.30 | ref |
| **bf16** | **0.85 (2.7x faster)** | **55.1 dB** |
| fp32 + tiling | 4.26 | 55.9 dB |
| bf16 + tiling | 1.88 | 52.9 dB |

55 dB is visually identical. Swapping the Wan VAE to bf16 saves ~1.45 s of 11.43 s (-12.7% end to end, arithmetic
from the stage times, not a measured full run). Tiling only costs time here: 192 GB HBM means no memory pressure.
Combined with torch.compile (10.13 s measured) the estimate is 10.13 - 1.45 = ~8.7 s (-24%); NOT measured together.

Other levers (hypotheses, not measured): FP8/MXFP4 GEMM for the transformer (GEMM dominates both models).

## Profiler fix (honesty note)

The first run summed `self_device_time_total` over all `key_averages()` rows. On ROCm the aten op that launches a kernel
also carries the device time, so ops + kernels were counted twice (GPU total 7266 ms for Wan vs ~3.7 s real).
Fixed by keeping only `device_type == CUDA` rows; the re-run totals match wall time (Wan 3705 ms, Qwen 1314 ms).
The category shares barely moved (Wan 61.5/17.6/20.9 -> 61.0/17.3/21.7), per-kernel % roughly doubled.
Use `profile_fixed/` for profile numbers, `main/` for everything else.

## Not done
- flash-attn package not installed (backend `flash` unavailable); no FP8 / Quark runs; no larger video sizes (where
  attention share rises); single run per config (step medians over 20/12 steps, no repeat runs).
