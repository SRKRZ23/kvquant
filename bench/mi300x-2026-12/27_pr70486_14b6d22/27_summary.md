Ran this PR's test on one MI300X (gfx942), PR head 14b6d22a8.

Environment:
```
GPU: AMD Instinct MI300X VF (gfx942:sramecc+:xnack-), 1 visible
ROCm: ? (torch HIP 7.16.26385)
torch: 2.14.0+rocm10.1.0
vLLM: 0.35.0rc1.dev928+g44d15cc43 (commit 44d15cc43)
PR #70486 head: 14b6d22a81f084c4bf3c4b9d374f7b948d2afd30
```

`test_triton_unified_attn_split_k_long_context`: 48 passed, 1990 deselected, 1921 warnings in 27.58s
Per-case: 48 passed of 48 cases (3 seq_len sets x 16/64 segments x 2 head configs x head size 128/256 x bf16/fp8 query).
- 16 segments: 24 passed
- 64 segments: 24 passed

Slowest cases:
```
4.10s call     tests/kernels/attention/test_triton_unified_attention.py::test_triton_unified_attn_split_k_long_context[None-128-num_heads0-16-seq_lens0]
0.69s call     tests/kernels/attention/test_triton_unified_attention.py::test_triton_unified_attn_split_k_long_context[q_dtype1-256-num_heads1-16-seq_lens1]
0.66s call     tests/kernels/attention/test_triton_unified_attention.py::test_triton_unified_attn_split_k_long_context[q_dtype1-256-num_heads1-64-seq_lens2]
0.64s call     tests/kernels/attention/test_triton_unified_attention.py::test_triton_unified_attn_split_k_long_context[q_dtype1-256-num_heads1-64-seq_lens0]
0.63s call     tests/kernels/attention/test_triton_unified_attention.py::test_triton_unified_attn_split_k_long_context[q_dtype1-256-num_heads0-64-seq_lens0]
```

Rest of `test_triton_unified_attention.py` on the same build: no pytest summary line

Full pytest output: <LOGS_URL>
