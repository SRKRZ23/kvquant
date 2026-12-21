# 90: PR #70448 + #70443 long prefill on MI300X (gfx942), Mistral-Large-4 dummy weights, 2 layers

vllm 0.36.0rc1.dev432+g4e761c0cd torch 2.14.0+rocm10.1.0; gfx942

| setup | scheduler | 4500 tok | 16384 tok | 32768 tok | OOM line |
|---|---|---|---|---|---|
| #70448 only, VLLM_ROCM_USE_AITER=0 | max_num_batched_tokens=16384 | OK 0.1 s | OK 0.4 s | OK 1.0 s |  |
| #70448 + #70443, VLLM_ROCM_USE_AITER=0 | max_num_batched_tokens=16384 | OK 0.1 s | OK 0.2 s | OK 0.4 s |  |
| #70448 + #70443, default env (AITER on) | max_num_batched_tokens=16384 | - | - | OK 0.4 s |  |

restore check #70448: clean (diff applies again)
restore check #70443: clean (diff applies again)

VERDICT both complete: no OOM without #70443 at these lengths on 192 GB (pairing not needed here); #70443 runs on gfx942
