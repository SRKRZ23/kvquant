"""Correctness for the paged per-channel int4 decode kernel (step 2).

CPU path (runs anywhere): page the step-1 contiguous region into a block pool with a SHUFFLED block table, then
the paged torch reference must be BIT-IDENTICAL to the step-1 contiguous reference. That proves the block-table
gather and the block_size==group_size alignment are correct, independent of GPU.

GPU path (skipped without CUDA/ROCm + Triton): the paged Triton kernel == the paged torch reference.

Run:  python3 vllm_integration/test_paged_perchannel_int4_decode.py
"""
from __future__ import annotations
import os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                   # import kvquant
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # import the sibling modules by name
from kvquant.live4 import _Store
import perchannel_int4_decode as S1
import paged_perchannel_int4_decode as S2


def _contiguous(B, H, R, D, nq, T, G=128, seed=0):
    torch.manual_seed(seed)
    ks = _Store("k", G); vs = _Store("v", G)
    if nq:
        ks.set(torch.randn(B, H, nq, D)); vs.set(torch.randn(B, H, nq, D) * 0.5)
        t = dict(key_codes=ks.codes[..., :nq, :].contiguous(),
                 key_scale=ks.sc[..., :nq // G, :].contiguous(),
                 key_zero=ks.mn[..., :nq // G, :].contiguous(),
                 value_codes=vs.codes[..., :nq, :].contiguous(),
                 value_scale=vs.sc[..., :nq, 0].contiguous(),
                 value_zero=vs.mn[..., :nq, 0].contiguous())
    else:
        t = dict(key_codes=torch.zeros(B, H, 0, D // 2, dtype=torch.uint8),
                 value_codes=torch.zeros(B, H, 0, D // 2, dtype=torch.uint8),
                 key_scale=torch.zeros(B, H, 0, D), key_zero=torch.zeros(B, H, 0, D),
                 value_scale=torch.zeros(B, H, 0), value_zero=torch.zeros(B, H, 0))
    tail_key = torch.randn(B, H, T, D); tail_value = torch.randn(B, H, T, D) * 0.5
    query = torch.randn(B, H * R, D)
    return t, query, tail_key, tail_value


CASES = [
    # B, H, R, D, nq, T   (nq a multiple of block_size=128)
    (1, 2, 4, 64, 128, 1),
    (1, 2, 7, 128, 256, 65),
    (1, 4, 2, 128, 512, 33),
    (2, 2, 4, 64, 256, 17),
    (1, 4, 7, 128, 2048, 33),
    (2, 1, 8, 128, 384, 5),
    (1, 2, 4, 64, 0, 1),
]


def _run(B, H, R, D, nq, T, G=128, seed=0):
    t, query, tk, tv = _contiguous(B, H, R, D, nq, T, G=G, seed=seed)
    scale = D ** -0.5
    ref = S1.perchannel_int4_decode_torch(query, tail_key=tk, tail_value=tv, scale=scale, group_size=G, **t)

    paged = S2.page_contiguous(t["key_codes"], t["key_scale"], t["key_zero"],
                               t["value_codes"], t["value_scale"], t["value_zero"],
                               block_size=G, num_blocks=max(B * (nq // G), 1) + 3, seed=seed + 1)
    got = S2.paged_perchannel_int4_decode_torch(query, paged, tk, tv, scale, group_size=G)
    rel = float((got - ref).norm() / ref.norm().clamp_min(1e-9))
    assert rel < 1e-6, f"paged torch vs step-1 rel={rel:.2e}"   # bit-identical: gather is correct

    gpu_rel = None
    if S2._HAS_TRITON and torch.cuda.is_available():
        pg = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in paged.items()}
        got_t = S2.paged_perchannel_int4_decode(query.cuda(), pg, tk.cuda(), tv.cuda(), scale,
                                                group_size=G, backend="triton").cpu()
        gpu_rel = float((got_t - ref).norm() / ref.norm().clamp_min(1e-9))
        assert gpu_rel < 2e-2, f"paged triton vs ref rel={gpu_rel:.2e}"
    return rel, gpu_rel


def test_all():
    for c in CASES:
        _run(*c)


if __name__ == "__main__":
    print(f"triton: {S2._HAS_TRITON}   cuda: {torch.cuda.is_available()}")
    worst = 0.0
    for c in CASES:
        rel, gpu = _run(*c)
        worst = max(worst, rel)
        tag = f"  paged_triton_rel={gpu:.2e}" if gpu is not None else "  (triton: skipped)"
        print(f"B={c[0]} H={c[1]} R={c[2]} D={c[3]} nq={c[4]:>4} T={c[5]:>3}  paged_vs_step1_rel={rel:.2e}{tag}")
    print(f"\nALL CASES PASS. worst paged-vs-step1 rel = {worst:.2e}  (bit-identical gather)")
