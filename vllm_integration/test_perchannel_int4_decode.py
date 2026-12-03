"""Correctness for the vLLM-style per-channel int4 decode kernel (step 1).

CPU path (runs anywhere, no Triton/GPU): the torch reference is validated against the PROVEN kvquant oracle
(kvquant.fused4.region_torch + _partial/_merge), using tensors extracted from a real kvquant.live4 int4 store so
the quantized bytes and the per-channel/per-token scale layout are exactly the real ones.

GPU path (skipped without CUDA/ROCm + Triton): the Triton kernel is validated against the torch reference.

Run directly:  python3 vllm_integration/test_perchannel_int4_decode.py
Or with pytest: pytest vllm_integration/test_perchannel_int4_decode.py
"""
from __future__ import annotations
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root -> import kvquant
from kvquant.live4 import _Store
from kvquant import fused4
from vllm_integration.perchannel_int4_decode import (
    perchannel_int4_decode_torch, perchannel_int4_decode,
    _dequant_keys, _dequant_values, _HAS_TRITON,
)


def _build(B, H, R, D, nq, T, G=128, seed=0):
    """Build a live4 int4 store and extract plain contiguous tensors in the vLLM-style layout."""
    torch.manual_seed(seed)
    ks = _Store("k", G)
    vs = _Store("v", G)
    if nq:
        ks.set(torch.randn(B, H, nq, D))
        vs.set(torch.randn(B, H, nq, D) * 0.5)
        key_codes = ks.codes[..., :nq, :].contiguous()
        key_scale = ks.sc[..., :nq // G, :].contiguous()
        key_zero = ks.mn[..., :nq // G, :].contiguous()
        value_codes = vs.codes[..., :nq, :].contiguous()
        value_scale = vs.sc[..., :nq, 0].contiguous()   # values store is [B,H,cap,1] -> per-token scalar
        value_zero = vs.mn[..., :nq, 0].contiguous()
    else:  # empty region: a first decode step before a full key group has accumulated
        key_codes = torch.zeros(B, H, 0, D // 2, dtype=torch.uint8)
        value_codes = torch.zeros(B, H, 0, D // 2, dtype=torch.uint8)
        key_scale = torch.zeros(B, H, 0, D)
        key_zero = torch.zeros(B, H, 0, D)
        value_scale = torch.zeros(B, H, 0)
        value_zero = torch.zeros(B, H, 0)
    tensors = dict(
        key_codes=key_codes, key_scale=key_scale, key_zero=key_zero,
        value_codes=value_codes, value_scale=value_scale, value_zero=value_zero,
        tail_key=torch.randn(B, H, T, D),
        tail_value=torch.randn(B, H, T, D) * 0.5,
    )
    query = torch.randn(B, H * R, D)
    return ks, vs, tensors, query


def _oracle(ks, vs, tensors, query, scale, nq, B, H, R, D):
    """Reference output via the proven kvquant.fused4 path (region_torch + tail partial + merge)."""
    q = query.reshape(B, H, R, D).float()
    parts = []
    if nq:
        parts.append(fused4.region_torch(q, ks, vs, scale, nq))
    parts.append(fused4._partial(q, tensors["tail_key"].float(), tensors["tail_value"].float(), scale))
    ref = fused4._merge(parts)
    return ref.reshape(B, H * R, D)


CASES = [
    # B, H, R, D, nq, T
    (1, 2, 4, 64, 128, 1),
    (1, 2, 4, 64, 128, 5),
    (1, 2, 7, 128, 256, 65),
    (1, 4, 2, 128, 384, 33),
    (2, 2, 4, 64, 256, 17),      # batch > 1: the contiguous kernel generalizes (vLLM decode batches sequences)
    (1, 1, 8, 128, 512, 1),
    (1, 2, 4, 64, 0, 1),         # empty region: only the tail (first decode step before a full group)
]


def _run_case(B, H, R, D, nq, T, G=128, seed=0):
    ks, vs, tensors, query = _build(B, H, R, D, nq, T, G=G, seed=seed)
    scale = D ** -0.5

    # 1) dequant layout matches the kvquant store exactly
    if nq:
        kd = _dequant_keys(tensors["key_codes"], tensors["key_scale"], tensors["key_zero"], G)
        vd = _dequant_values(tensors["value_codes"], tensors["value_scale"], tensors["value_zero"])
        assert torch.allclose(kd, ks.dequant(0, nq, torch.float32), atol=1e-4), "key dequant mismatch"
        assert torch.allclose(vd, vs.dequant(0, nq, torch.float32), atol=1e-4), "value dequant mismatch"

    # 2) full torch reference == proven fused4 oracle
    ref = _oracle(ks, vs, tensors, query, scale, nq, B, H, R, D)
    got = perchannel_int4_decode_torch(query, scale=scale, group_size=G, **tensors)
    rel = (got - ref).norm() / ref.norm().clamp_min(1e-9)
    assert rel < 1e-5, f"torch ref vs oracle rel={rel:.2e}"

    # 3) dispatcher torch path == explicit torch reference
    got2 = perchannel_int4_decode(query, scale=scale, group_size=G, backend="torch", **tensors)
    assert torch.allclose(got, got2), "dispatcher torch path differs"

    # 4) GPU-gated: Triton kernel == torch reference
    gpu_rel = None
    if _HAS_TRITON and torch.cuda.is_available():
        dev = "cuda"
        gt = {k: v.to(dev) for k, v in tensors.items()}
        gq = query.to(dev)
        got_tri = perchannel_int4_decode(gq, scale=scale, group_size=G, backend="triton", **gt).cpu()
        gpu_rel = (got_tri - ref).norm() / ref.norm().clamp_min(1e-9)
        assert gpu_rel < 2e-2, f"triton vs ref rel={gpu_rel:.2e}"
    return float(rel), (float(gpu_rel) if gpu_rel is not None else None)


def test_all_cases():
    for c in CASES:
        _run_case(*c)


if __name__ == "__main__":
    print(f"triton available: {_HAS_TRITON}   cuda: {torch.cuda.is_available()}")
    worst = 0.0
    for c in CASES:
        rel, gpu = _run_case(*c)
        worst = max(worst, rel)
        tag = f"  triton_rel={gpu:.2e}" if gpu is not None else "  (triton: skipped)"
        print(f"B={c[0]} H={c[1]} R={c[2]} D={c[3]} nq={c[4]:>4} T={c[5]:>3}  torch_rel={rel:.2e}{tag}")
    print(f"\nALL CASES PASS. worst torch-ref-vs-oracle rel = {worst:.2e}")
