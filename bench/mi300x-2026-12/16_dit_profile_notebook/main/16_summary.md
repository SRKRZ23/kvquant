# 16: DiT inference on one MI300X (Diffusers), where the time goes

## Wan-AI/Wan2.1-T2V-1.3B-Diffusers (video, 480x832x33, 20 steps, bf16)

torch 2.15.0+rocm10.2.0 / diffusers 0.43.0 / AMD Instinct MI300X VF; load 18.6 s

Baseline (native SDPA, eager): 11.43 s total, 446.9 ms per denoise step (CFG included), peak 22.3 GB. Stages (s): text_encoder 0.05, transformer 8.89, vae_decode 2.33, rest 0.16

| attention backend | works on gfx942 | ms / step | total s | PSNR vs native (dB) |
|---|---|---|---|---|
| native | yes | 446.3 | 11.38 | identical |
| _native_flash | yes | 445.8 | 11.35 | identical |
| _native_efficient | yes | 444.6 | 11.3 | identical |
| _native_math | yes | 2642.2 | 55.25 | 35.93 |
| flash | no: RuntimeError: Flash Attention backend 'flash' is not usable because of missing package or  | - | - | - |
| aiter_fa2_hub | yes | 448.1 | 11.38 | 20.9 |
| flex | yes | 4356.5 | 89.55 | 36.27 |

torch.compile(transformer): first call 51.4 s (compile), then 387.3 ms/step, 10.13 s total, PSNR 34.36 dB

Profile (3 steps, whole pipeline, eager, native SDPA): GPU time share gemm/conv 61.5%, other 20.9%, attention 17.6%

| kernel | ms | % | calls |
|---|---|---|---|
| `aten::miopen_convolution` | 1848.4 | 25.4 | 347 |
| `_ZN2ck16tensor_operation6device12_GLOBAL__N_149kernel_grouped_conv_fwd` | 749.9 | 10.3 | 147 |
| `aten::_flash_attention_forward` | 591.3 | 8.1 | 360 |
| `_ZN5aiter24fmha_fwd_hd128_bf16_rtneE.kd` | 591.3 | 8.1 | 360 |
| `_ZN2ck16tensor_operation6device12_GLOBAL__N_149kernel_grouped_conv_fwd` | 572.8 | 7.9 | 48 |
| `aten::addmm` | 395.4 | 5.4 | 1836 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT384x192x64_MI16x16x1_SN` | 261.2 | 3.6 | 1260 |
| `_ZN2ck16tensor_operation6device12_GLOBAL__N_149kernel_grouped_conv_fwd` | 208.6 | 2.9 | 56 |

## Qwen/Qwen-Image (image, 1024x1024, 12 steps, bf16)

torch 2.15.0+rocm10.2.0 / diffusers 0.43.0 / AMD Instinct MI300X VF; load 52.2 s

Baseline (native SDPA, eager): 4.92 s total, 398.2 ms per denoise step (CFG included), peak 57.9 GB. Stages (s): text_encoder 0.05, transformer 4.77, vae_decode 0.08, rest 0.02

| attention backend | works on gfx942 | ms / step | total s | PSNR vs native (dB) |
|---|---|---|---|---|
| native | yes | 399.5 | 4.92 | identical |
| _native_flash | yes | 401.5 | 4.95 | identical |
| _native_efficient | yes | 403.3 | 4.97 | identical |
| _native_math | yes | 1122.7 | 13.62 | 30.81 |
| flash | no: RuntimeError: Flash Attention backend 'flash' is not usable because of missing package or  | - | - | - |
| aiter_fa2_hub | yes | 404.2 | 4.98 | 30.67 |
| flex | yes | 1712.5 | 20.8 | 38.52 |

torch.compile(transformer): first call 162.7 s (compile), then 344.4 ms/step, 4.28 s total, PSNR 34.69 dB

Profile (3 steps, whole pipeline, eager, native SDPA): GPU time share gemm/conv 54.4%, other 28.8%, attention 16.8%

| kernel | ms | % | calls |
|---|---|---|---|
| `aten::addmm` | 630.9 | 24.0 | 5244 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x224x64_MI16x16x1_SN` | 351.8 | 13.4 | 720 |
| `aten::_flash_attention_forward` | 220.8 | 8.4 | 417 |
| `_ZN5aiter24fmha_fwd_hd128_bf16_rtneE.kd` | 211.1 | 8.0 | 360 |
| `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x224x64_MI16x16x1_SN` | 202.1 | 7.7 | 1440 |
| `aten::mul` | 104.2 | 4.0 | 7822 |
| `aten::copy_` | 81.0 | 3.1 | 6298 |
| `aten::add` | 58.0 | 2.2 | 6175 |

