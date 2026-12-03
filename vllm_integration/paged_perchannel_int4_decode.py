"""GQA-aware per-channel int4 decode attention on a PAGED KV layout - vLLM-style step-2 kernel.

Step 2 of the integration plan: take the step-1 contiguous kernel (perchannel_int4_decode.py) and make it read
vLLM's paged KV cache - a pool of fixed-size blocks gathered per sequence through a block table - instead of a
contiguous per-sequence store. The design choice that keeps per-channel key scales cheap under paging:

    block_size == group_size (e.g. 128)  ->  exactly one key group per block  ->  one (scale, zero) per channel
    per block, loaded by the block's physical id. No key group ever straddles two non-adjacent physical blocks.

Only the QUANTIZED region is paged. The full-precision tail (the newest sub-block residual + the new token) stays
contiguous, exactly as in step 1 - reconciling the write path of the residual is a separate concern.

Paged layout (quantized region), num_blocks physical blocks, block_size tokens each, H kv heads, head dim D:
* keys:   codes  uint8 [num_blocks, block_size, H, D//2]      (low nibble -> even dim 2j, high -> odd 2j+1)
          scale  fp16  [num_blocks, H, D]                     per channel, ONE group per block
          zero   fp16  [num_blocks, H, D]
* values: codes  uint8 [num_blocks, block_size, H, D//2]
          scale  fp16  [num_blocks, block_size, H]            per token
          zero   fp16  [num_blocks, block_size, H]
* block_table  int32 [B, max_blocks]   logical block j of sequence b -> physical block id (unused slots -1)
* seq_len_q    int32 [B]               number of quantized tokens per sequence (a multiple of block_size)
* tail key/value fp16 [B, H, T, D]     full-precision residual + new token (T <= 128)
* query        [B, Hq, D]              Hq = H * R

`paged_perchannel_int4_decode` dispatches to the Triton kernel on CUDA/ROCm and the torch reference on CPU. The
torch reference gathers each sequence's blocks via the block table and reuses the PROVEN step-1 math, so a paged
run with any (even shuffled) block table is bit-identical to the step-1 contiguous run - that is the step-2
correctness contract.
"""
from __future__ import annotations
import torch

from perchannel_int4_decode import (
    perchannel_int4_decode_torch, _softmax_partial, _merge_partials, _HAS_TRITON,
)
if _HAS_TRITON:
    import triton
    import triton.language as tl


# =========================================================================== paging helpers + torch reference
def page_contiguous(key_codes, key_scale, key_zero, value_codes, value_scale, value_zero,
                    block_size, block_table=None, num_blocks=None, seed=0):
    """Pack contiguous step-1 region tensors into a paged pool + block table (for tests and the write path).

    key_codes [B,H,N,D//2], key_scale/zero [B,H,N//block_size,D], value_codes [B,H,N,D//2],
    value_scale/zero [B,H,N]. N a multiple of block_size, equal across the batch here (ragged lengths are
    supported at read time via seq_len_q). Returns the paged tensors + block_table + seq_len_q.
    """
    B, H, N, D2 = key_codes.shape
    D = D2 * 2
    assert N % block_size == 0
    nblk_per_seq = N // block_size
    total = B * nblk_per_seq
    if num_blocks is None:
        num_blocks = total
    # assign physical blocks; optionally shuffle so the block table is non-trivial
    if block_table is None:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(num_blocks, generator=g)[:total]
        block_table = perm.reshape(B, nblk_per_seq).to(torch.int32)
    kc = key_codes.new_zeros((num_blocks, block_size, H, D2))
    vc = value_codes.new_zeros((num_blocks, block_size, H, D2))
    ks = key_scale.new_zeros((num_blocks, H, D))
    kz = key_zero.new_zeros((num_blocks, H, D))
    vs = value_scale.new_zeros((num_blocks, block_size, H))
    vz = value_zero.new_zeros((num_blocks, block_size, H))
    for b in range(B):
        for j in range(nblk_per_seq):
            phys = int(block_table[b, j])
            sl = slice(j * block_size, (j + 1) * block_size)
            kc[phys] = key_codes[b, :, sl, :].permute(1, 0, 2)          # [block_size, H, D//2]
            vc[phys] = value_codes[b, :, sl, :].permute(1, 0, 2)
            ks[phys] = key_scale[b, :, j, :]                            # [H, D]
            kz[phys] = key_zero[b, :, j, :]
            vs[phys] = value_scale[b, :, sl].permute(1, 0)              # [block_size, H]
            vz[phys] = value_zero[b, :, sl].permute(1, 0)
    seq_len_q = torch.full((B,), N, dtype=torch.int32)
    return dict(key_codes_pool=kc, key_scale_pool=ks, key_zero_pool=kz,
                value_codes_pool=vc, value_scale_pool=vs, value_zero_pool=vz,
                block_table=block_table, seq_len_q=seq_len_q, block_size=block_size)


def _gather_sequence(paged, b, H, D):
    """Reconstruct sequence b's contiguous step-1 region tensors from the paged pool via the block table."""
    bs = paged["block_size"]
    n = int(paged["seq_len_q"][b]); nblk = n // bs
    if n == 0:  # empty region: a first decode step before a full block has accumulated
        z = paged["key_codes_pool"]
        return (z.new_zeros((1, H, 0, D // 2)), z.new_zeros((1, H, 0, D), dtype=torch.float32),
                z.new_zeros((1, H, 0, D), dtype=torch.float32), z.new_zeros((1, H, 0, D // 2)),
                z.new_zeros((1, H, 0), dtype=torch.float32), z.new_zeros((1, H, 0), dtype=torch.float32))
    phys = paged["block_table"][b, :nblk].long()
    kc = paged["key_codes_pool"][phys].permute(2, 0, 1, 3).reshape(1, H, n, -1).contiguous()    # [1,H,n,D//2]
    vc = paged["value_codes_pool"][phys].permute(2, 0, 1, 3).reshape(1, H, n, -1).contiguous()
    ks = paged["key_scale_pool"][phys].permute(1, 0, 2)[None].contiguous()                      # [1,H,nblk,D]
    kz = paged["key_zero_pool"][phys].permute(1, 0, 2)[None].contiguous()
    vs = paged["value_scale_pool"][phys].permute(2, 0, 1).reshape(1, H, n).contiguous()         # [1,H,n]
    vz = paged["value_zero_pool"][phys].permute(2, 0, 1).reshape(1, H, n).contiguous()
    return kc, ks, kz, vc, vs, vz


def paged_perchannel_int4_decode_torch(query, paged, tail_key, tail_value, scale, group_size=128):
    """Reference: gather each sequence's blocks and reuse the proven step-1 torch path. query [B,Hq,D]->[B,Hq,D]."""
    B, Hq, D = query.shape
    H = paged["key_codes_pool"].shape[2]
    outs = []
    for b in range(B):
        kc, ks, kz, vc, vs, vz = _gather_sequence(paged, b, H, D)
        out_b = perchannel_int4_decode_torch(
            query[b:b + 1], key_codes=kc, key_scale=ks, key_zero=kz,
            value_codes=vc, value_scale=vs, value_zero=vz,
            tail_key=tail_key[b:b + 1], tail_value=tail_value[b:b + 1], scale=scale, group_size=group_size)
        outs.append(out_b)
    return torch.cat(outs, 0)


# ============================================================================================ Triton paged kernel
if _HAS_TRITON:
    @triton.jit
    def _paged_perchannel_int4_decode_kernel(
        Q, KC, KS, KZ, VC, VS, VZ, BT, OM, OL, OO,
        s_qb, s_qh, s_qr,
        s_pblk, s_ptok, s_phh,           # pool strides: block, token-in-block, head  (codes [nblk,bs,H,D2])
        s_sblk, s_shh,                   # key scale/zero pool strides: block, head    (scale [nblk,H,D])
        s_vsblk, s_vstok,                # value scale/zero pool strides: block, token
        s_btb,                           # block_table stride: batch (row-major [B,max_blocks])
        NBLK, R, H, S, scaling,
        BS: tl.constexpr, G: tl.constexpr, D2: tl.constexpr, RP: tl.constexpr,
    ):
        """Region A on a paged cache: one program per (b, kv-head, logical block). It loads the physical block id
        from the block table, dequantizes that block's BS tokens (per-channel key scale from the block, per-token
        value scales), runs an online softmax for all R query heads of the kv head, and writes raw partials that
        the step-1 tail/merge kernel combines. block_size == group_size, so one key group == one block."""
        pid_bh = tl.program_id(0)
        pid_blk = tl.program_id(1)        # logical block index within the sequence
        b = pid_bh // H
        h = pid_bh % H
        if pid_blk >= NBLK:
            return
        phys = tl.load(BT + b * s_btb + pid_blk)
        offs_r = tl.arange(0, RP)
        offs_j = tl.arange(0, D2)
        offs_t = tl.arange(0, BS)
        rmask = offs_r < R
        qb = Q + b * s_qb + h * s_qh + offs_r[:, None] * s_qr
        q_e = (tl.load(qb + 2 * offs_j[None, :], mask=rmask[:, None], other=0.0) * scaling).to(tl.float16)
        q_o = (tl.load(qb + 2 * offs_j[None, :] + 1, mask=rmask[:, None], other=0.0) * scaling).to(tl.float16)
        # key per-channel scale/zero for this block (one group per block)
        ksb = KS + phys * s_sblk + h * s_shh
        kzb = KZ + phys * s_sblk + h * s_shh
        ks_e = tl.load(ksb + 2 * offs_j).to(tl.float32); ks_o = tl.load(ksb + 2 * offs_j + 1).to(tl.float32)
        kz_e = tl.load(kzb + 2 * offs_j).to(tl.float32); kz_o = tl.load(kzb + 2 * offs_j + 1).to(tl.float32)
        base = phys * s_pblk + h * s_phh + offs_t[:, None] * s_ptok
        kc = tl.load(KC + base + offs_j[None, :])
        k_e = ((kc & 15).to(tl.float32) * ks_e[None, :] + kz_e[None, :]).to(tl.float16)
        k_o = ((kc >> 4).to(tl.float32) * ks_o[None, :] + kz_o[None, :]).to(tl.float16)
        s = tl.dot(q_e, tl.trans(k_e)) + tl.dot(q_o, tl.trans(k_o))        # [RP, BS]
        m_i = tl.max(s, 1)
        p = tl.exp(s - m_i[:, None])
        l_i = tl.sum(p, 1)
        vc = tl.load(VC + base + offs_j[None, :])
        vsc = tl.load(VS + phys * s_vsblk + offs_t * s_vstok + h).to(tl.float32)
        vzp = tl.load(VZ + phys * s_vsblk + offs_t * s_vstok + h).to(tl.float32)
        v_e = ((vc & 15).to(tl.float32) * vsc[:, None] + vzp[:, None]).to(tl.float16)
        v_o = ((vc >> 4).to(tl.float32) * vsc[:, None] + vzp[:, None]).to(tl.float16)
        pp = p.to(tl.float16)
        acc_e = tl.dot(pp, v_e)
        acc_o = tl.dot(pp, v_o)
        row = (pid_bh * S + pid_blk) * RP + offs_r
        tl.store(OM + row, m_i)
        tl.store(OL + row, l_i)
        ob = OO + row[:, None] * (2 * D2)
        tl.store(ob + 2 * offs_j[None, :], acc_e)
        tl.store(ob + 2 * offs_j[None, :] + 1, acc_o)


def _decode_paged_triton(query, paged, tail_key, tail_value, scale, group_size):
    """GPU path: one region partial per (b,h,block) via the block table, then the step-1 tail/merge kernel."""
    from perchannel_int4_decode import _perchannel_int4_tail_merge_kernel
    B, Hq, D = query.shape
    H = paged["key_codes_pool"].shape[2]
    R = Hq // H
    bs = paged["block_size"]
    seq = paged["seq_len_q"]
    nblk_max = int((seq.max().item()) // bs) if seq.numel() else 0
    RP = max(16, 1 << (R - 1).bit_length())
    dev = query.device
    q = query.reshape(B, H, R, D).float().contiguous()
    out = torch.empty_like(q)
    S = nblk_max
    kc = paged["key_codes_pool"]; vc = paged["value_codes_pool"]
    ks = paged["key_scale_pool"]; kz = paged["key_zero_pool"]
    vs = paged["value_scale_pool"]; vz = paged["value_zero_pool"]
    bt = paged["block_table"].to(torch.int32)
    if S:
        OM = torch.empty(B * H, S, RP, device=dev, dtype=torch.float32)
        OL = torch.empty_like(OM)
        OO = torch.empty(B * H, S, RP, D, device=dev, dtype=torch.float32)
        _paged_perchannel_int4_decode_kernel[(B * H, S)](
            q, kc, ks, kz, vc, vs, vz, bt, OM, OL, OO,
            q.stride(0), q.stride(1), q.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            ks.stride(0), ks.stride(1),
            vs.stride(0), vs.stride(1),
            bt.stride(0),
            nblk_max, R, H, S, scale,
            BS=bs, G=group_size, D2=D // 2, RP=RP,
        )
    else:
        OM = OL = OO = q
    tk = tail_key.float().contiguous(); tv = tail_value.float().contiguous()
    T = tk.shape[2]
    _perchannel_int4_tail_merge_kernel[(B * H,)](
        q, tk, tv, OM, OL, OO, out,
        q.stride(0), q.stride(1), q.stride(2), tk.stride(0), tk.stride(1), tk.stride(2),
        T, R, H, S, scale, D=D, BT=128, RP=RP,
    )
    return out.reshape(B, Hq, D).to(query.dtype)


# =================================================================================================== dispatcher
def paged_perchannel_int4_decode(query, paged, tail_key, tail_value, scale, group_size=128, backend="auto"):
    """GQA-aware per-channel int4 decode over a paged KV cache. Triton on CUDA/ROCm, torch reference on CPU."""
    use_triton = (backend == "triton") or (backend == "auto" and _HAS_TRITON and query.is_cuda)
    if use_triton:
        return _decode_paged_triton(query, paged, tail_key, tail_value, scale, group_size)
    return paged_perchannel_int4_decode_torch(query, paged, tail_key, tail_value, scale, group_size)
