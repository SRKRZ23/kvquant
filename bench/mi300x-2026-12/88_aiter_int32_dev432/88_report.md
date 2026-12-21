# 88: standalone repros of the AITER cases that killed the process in idea 79 (MI300X)

torch 2.14.0+rocm10.1.0, aiter ?, AMD Instinct MI300X VF; 306.8 s

| case | elements | > 2^31 | outcome | head err | tail err | note |
|---|---|---|---|---|---|---|
| rope_T1048575_Hq16_Hk2_D128 | 2147481600 | False | ran | 4.95e-03 | 3.96e-03 |  |
| rope_T1048577_Hq16_Hk2_D128 | 2147485696 | True | memory_fault |  |  | Falling back to file-based dump. Set HSA_COREDUMP_PATTERN to override. |
| rope_T1100000_Hq16_Hk2_D128 | 2252800000 | True | memory_fault |  |  | Falling back to file-based dump. Set HSA_COREDUMP_PATTERN to override. |
| rope_T270000_Hq64_Hk8_D128 | 2211840000 | True | memory_fault |  |  | Falling back to file-based dump. Set HSA_COREDUMP_PATTERN to override. |
| gemm_opgemm_a8w8_blockscale_M131071_N256_K16384 | 2147467264 | False | ran | 2.57e-03 | 2.44e-03 |  |
| gemm_opgemm_a8w8_blockscale_M131073_N256_K16384 | 2147500032 | True | memory_fault |  |  | Falling back to file-based dump. Set HSA_COREDUMP_PATTERN to override. |
| gemm_opgemm_a8w8_blockscale_M150000_N256_K16384 | 2457600000 | True | memory_fault |  |  | Falling back to file-based dump. Set HSA_COREDUMP_PATTERN to override. |
| gemm_opgemm_a8w8_blockscale_bpreshuffle_M131071_N256_K16384 | 2147467264 | False | ran | 2.57e-03 | 2.44e-03 |  |
| gemm_opgemm_a8w8_blockscale_bpreshuffle_M131073_N256_K16384 | 2147500032 | True | ran | 2.75e-03 | 2.50e-03 |  |
| gemm_opgemm_a8w8_blockscale_bpreshuffle_M150000_N256_K16384 | 2457600000 | True | ran | 2.53e-03 | 2.57e-03 |  |
| gemm_opgemm_a8w8_blockscale_M270000_N256_K8192 | 2211840000 | True | memory_fault |  |  | Falling back to file-based dump. Set HSA_COREDUMP_PATTERN to override. |
| topk_E8_k2_M1_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M2_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M4_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M5_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M8_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M64_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M1_dtfloat32_renormFalse |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E8_k2_M1_dtbfloat16_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E16_k2_M1_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E64_k6_M1_dtfloat32_renormTrue |  |  | abort_no_kernel |  |  | [AITER] /app/aiter/aiter_meta/csrc/py_itfs_cu/asm_topksoftmax.cu:58 get_heuristic_kernel_topksoftmax: cannot get heurist |
| topk_E128_k8_M1_dtfloat32_renormTrue |  |  | ran |  |  | err 1.22e-07 |
| topk_E256_k8_M1_dtfloat32_renormTrue |  |  | ran |  |  | err 7.17e-08 |

## Findings

- rope_cached_thd_positions_offsets_2c_fwd_inplace: INT32 LINE: all below 2^31 OK, all above fail
- gemm_a8w8_blockscale: INT32 LINE: all below 2^31 OK, all above fail
- gemm_a8w8_blockscale_bpreshuffle: below 2^31: 0/1 bad, above: 0/2 bad
- topk_softmax_asm: 10/12 configs abort the process (no heuristic kernel): topk_E8_k2_M1_dtfloat32_renormTrue, topk_E8_k2_M2_dtfloat32_renormTrue, topk_E8_k2_M4_dtfloat32_renormTrue, topk_E8_k2_M5_dtfloat32_renormTrue, topk_E8_k2_M8_dtfloat32_renormTrue, topk_E8_k2_M64_dtfloat32_renormTrue, topk_E8_k2_M1_dtfloat32_renormFalse, topk_E8_k2_M1_dtbfloat16_renormTrue, topk_E16_k2_M1_dtfloat32_renormTrue, topk_E64_k6_M1_dtfloat32_renormTrue

## vLLM call sites (installed package)
```
model_executor/kernels/linear/mxfp8/aiter.py:109:        out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
model_executor/kernels/linear/mxfp8/rocm_block32_gemm.py:896:    from aiter import gemm_a8w8_blockscale_bpreshuffle
model_executor/kernels/linear/mxfp8/rocm_block32_gemm.py:902:        gemm_a8w8_blockscale_bpreshuffle(
model_executor/kernels/linear/fp8/aiter.py:578:            gemm_a8w8_blockscale_op = (
model_executor/kernels/linear/fp8/aiter.py:579:                rocm_aiter_ops.triton_gemm_a8w8_blockscale_preshuffle
model_executor/kernels/linear/fp8/aiter.py:582:            gemm_a8w8_blockscale_op = rocm_aiter_ops.triton_gemm_a8w8_blockscale
model_executor/kernels/linear/fp8/aiter.py:584:            gemm_a8w8_blockscale_op = rocm_aiter_ops.gemm_a8w8_blockscale
model_executor/kernels/linear/fp8/aiter.py:586:        return gemm_a8w8_blockscale_op(
_aiter_ops.py:1187:def _rocm_aiter_triton_gemm_a8w8_blockscale_impl(
_aiter_ops.py:1194:    from aiter.ops.triton.gemm_a8w8_blockscale import gemm_a8w8_blockscale
_aiter_ops.py:1196:    return gemm_a8w8_blockscale(A, B, As, Bs, dtype=output_dtype)
_aiter_ops.py:1199:def _rocm_aiter_triton_gemm_a8w8_blockscale_fake(
_aiter_ops.py:1295:def _rocm_aiter_triton_gemm_a8w8_blockscale_preshuffle_impl(
_aiter_ops.py:1302:    from aiter.ops.triton.gemm_a8w8_blockscale import gemm_a8w8_blockscale_preshuffle
_aiter_ops.py:1305:    return gemm_a8w8_blockscale_preshuffle(
_aiter_ops.py:1318:def _rocm_aiter_triton_gemm_a8w8_blockscale_preshuffle_fake(
_aiter_ops.py:1328:def _rocm_aiter_gemm_a8w8_blockscale_impl(
_aiter_ops.py:1335:    from aiter import gemm_a8w8_blockscale
_aiter_ops.py:1337:    return gemm_a8w8_blockscale(A, B, As, Bs, dtype=output_dtype)
_aiter_ops.py:1340:def _rocm_aiter_gemm_a8w8_blockscale_fake(
_aiter_ops.py:1353:def _rocm_aiter_gemm_a8w8_blockscale_bpreshuffle_impl(
_aiter_ops.py:1360:    from aiter import gemm_a8w8_blockscale_bpreshuffle
_aiter_ops.py:1363:    return gemm_a8w8_blockscale_bpreshuffle(A, B, As, Bs, dtype=output_dtype)
_aiter_ops.py:1366:def _rocm_aiter_gemm_a8w8_blockscale_bpreshuffle_fake(
_aiter_ops.py:2202:        rope_cached_thd_positions_offsets_2c_fwd_inplace,
_aiter_ops.py:2217:    rope_cached_thd_positions_offsets_2c_fwd_inplace(
_aiter_ops.py:2506:        - GEMM operations: gemm_a8w8, gemm_a8w8_blockscale
_aiter_ops.py:2511:        - Triton ops: triton_rotary_embed, triton_fp8_bmm, triton_gemm_a8w8_blockscale
_aiter_ops.py:3792:                op_name="rocm_aiter_triton_gemm_a8w8_blockscale",
_aiter_ops.py:3793:                op_func=_rocm_aiter_triton_gemm_a8w8_blockscale_impl,
_aiter_ops.py:3794:                fake_impl=_rocm_aiter_triton_gemm_a8w8_blockscale_fake,
_aiter_ops.py:3810:                op_name="rocm_aiter_triton_gemm_a8w8_blockscale_preshuffle",
_aiter_ops.py:3811:                op_func=_rocm_aiter_triton_gemm_a8w8_blockscale_preshuffle_impl,
_aiter_ops.py:3812:                fake_impl=_rocm_aiter_triton_gemm_a8w8_blockscale_preshuffle_fake,
_aiter_ops.py:3816:                op_name="rocm_aiter_gemm_a8w8_blockscale",
_aiter_ops.py:3817:                op_func=_rocm_aiter_gemm_a8w8_blockscale_impl,
_aiter_ops.py:3818:                fake_impl=_rocm_aiter_gemm_a8w8_blockscale_fake,
_aiter_ops.py:3822:                op_name="rocm_aiter_gemm_a8w8_blockscale_bpreshuffle",
_aiter_ops.py:3823:                op_func=_rocm_aiter_gemm_a8w8_blockscale_bpreshuffle_impl,
_aiter_ops.py:3824:                fake_impl=_rocm_aiter_gemm_a8w8_blockscale_bpreshuffle_fake,
```
VERDICT 6 memory faults, 10 no-kernel aborts, 2 ops with a clean 2^31 line
