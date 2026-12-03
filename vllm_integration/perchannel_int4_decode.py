"""GQA-aware per-channel int4 decode attention, contiguous layout - vLLM-style step-1 kernel.

This is step 1 of the vLLM integration plan (INTEGRATION_PLAN.md): a standalone Triton kernel in the style of
``vllm/v1/attention/ops/`` that reads a 4-bit KV cache directly during decode and runs attention without
dequantizing the whole cache, keeping PER-CHANNEL key scales (the quality lever on Qwen2.5) and per-token value
scales. No vLLM paged wiring yet - the layout here is a single CONTIGUOUS per-(batch, kv-head) store, so the math
and the GQA/per-channel design can be proven against the kvquant reference oracle before the paged-cache adapter
(step 2) and backend wiring (step 3).

Honest framing (see INTEGRATION_PLAN.md): the reference implementation and correctness oracle is
``kvquant.fused4`` (region_torch + _partial/_merge). This module re-expresses the SAME math in vLLM's kernel
conventions - plain tensors in, explicit strides, fp16 operands into tl.dot with fp32 accumulators, online
softmax - so it can become the first upstream PR. It is NOT a claim that this kernel beats vLLM's bf16 decode; it
is the design that removes vLLM's measured 3.3x-3.7x int4-decode penalty at long context (RESULT_B1_2026-12-03.md).

Layout (contiguous, one store per (batch B, kv-head H), sequence length N a multiple of ``group_size``):

* keys:   codes  uint8  [B, H, N, D//2]   two nibbles/byte, low nibble -> even dim 2j, high nibble -> odd 2j+1
          scale  fp16   [B, H, N//group_size, D]   per channel, one set per group of ``group_size`` tokens
          zero   fp16   [B, H, N//group_size, D]   (the group/channel minimum; dequant = code*scale + zero)
* values: codes  uint8  [B, H, N, D//2]
          scale  fp16   [B, H, N]          per token (one scalar per token, no per-channel for values)
          zero   fp16   [B, H, N]
* tail:   key/value fp16 [B, H, T, D]   the full-precision residual (< one key group) plus the new token, T <= 128

Query is one token per sequence: ``query`` [B, Hq, D] with Hq = H * R (R query heads share one kv head, GQA).

``perchannel_int4_decode`` dispatches to the Triton kernels on CUDA/ROCm and to the torch reference on CPU (and
wherever Triton is absent, e.g. macOS). The torch reference is the CPU-testable path and is bit-close to the
kvquant oracle.
"""
from __future__ import annotations

import torch

try:  # Triton is optional; the torch reference covers CPU and the correctness tests
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    _HAS_TRITON = False


# ======================================================================= dequant + torch reference (CPU-testable)
def _dequant_keys(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                  group_size: int, dtype=torch.float32) -> torch.Tensor:
    """keys [B,H,N,D//2] uint8 with per-channel/per-group scale,zero [B,H,N//G,D] -> [B,H,N,D] dequantized.

    Low nibble is even dim 2j, high nibble is odd dim 2j+1 - the same interleave the packer uses, so no
    de-interleave is needed on the kernel side (even/odd halves stay separate through the dot product).
    """
    B, H, N, D2 = codes.shape
    D = D2 * 2
    g = torch.arange(N, device=codes.device) // group_size            # [N] group index per token
    sc = scale.index_select(2, g).to(dtype)                           # [B,H,N,D]
    zp = zero.index_select(2, g).to(dtype)
    lo = (codes & 0xF).to(dtype)
    hi = (codes >> 4).to(dtype)
    out = codes.new_empty((B, H, N, D), dtype=dtype)
    out[..., 0::2] = lo * sc[..., 0::2] + zp[..., 0::2]
    out[..., 1::2] = hi * sc[..., 1::2] + zp[..., 1::2]
    return out


def _dequant_values(codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                    dtype=torch.float32) -> torch.Tensor:
    """values [B,H,N,D//2] uint8 with per-token scalar scale,zero [B,H,N] -> [B,H,N,D] dequantized."""
    B, H, N, D2 = codes.shape
    D = D2 * 2
    sc = scale.to(dtype)[..., None]                                   # [B,H,N,1]
    zp = zero.to(dtype)[..., None]
    lo = (codes & 0xF).to(dtype)
    hi = (codes >> 4).to(dtype)
    out = codes.new_empty((B, H, N, D), dtype=dtype)
    out[..., 0::2] = lo * sc + zp
    out[..., 1::2] = hi * sc + zp
    return out


def _softmax_partial(q, k, v, scale):
    """one flash-attention partial: q [B,H,R,D] over k,v [B,H,M,D] (fp32) -> (m [B,H,R], l [B,H,R], o [B,H,R,D])"""
    s = torch.einsum("bhrd,bhmd->bhrm", q, k) * scale
    m = s.amax(-1)
    p = torch.exp(s - m[..., None])
    return m, p.sum(-1), torch.einsum("bhrm,bhmd->bhrd", p, v)


def _merge_partials(parts):
    m = torch.stack([p[0] for p in parts]).amax(0)
    l = sum(p[1] * torch.exp(p[0] - m) for p in parts)
    o = sum(p[2] * torch.exp(p[0] - m)[..., None] for p in parts)
    return o / l[..., None]


def perchannel_int4_decode_torch(query, key_codes, key_scale, key_zero,
                                 value_codes, value_scale, value_zero,
                                 tail_key, tail_value, scale, group_size=128):
    """Reference implementation of the same math as the Triton kernel, on contiguous tensors. CPU-runnable.

    query [B, Hq, D]; returns [B, Hq, D]. See module docstring for the cache tensor shapes.
    """
    B, Hq, D = query.shape
    H = key_codes.shape[1]
    assert Hq % H == 0, f"Hq {Hq} not a multiple of num_kv_heads {H}"
    R = Hq // H
    q = query.reshape(B, H, R, D).float()
    parts = []
    N = key_codes.shape[2]
    if N:
        k = _dequant_keys(key_codes, key_scale, key_zero, group_size)
        v = _dequant_values(value_codes, value_scale, value_zero)
        parts.append(_softmax_partial(q, k, v, scale))
    parts.append(_softmax_partial(q, tail_key.float(), tail_value.float(), scale))
    out = _merge_partials(parts)
    return out.reshape(B, Hq, D).to(query.dtype)


# ======================================================================================= Triton kernels (GPU path)
if _HAS_TRITON:
    @triton.jit
    def _perchannel_int4_decode_kernel(
        Q, KC, KS, KZ, VC, VS, VZ, OM, OL, OO,
        s_qb, s_qh, s_qr,
        s_kcb, s_kch, s_kcn,
        s_ksb, s_ksh, s_ksg,
        s_vcb, s_vch, s_vcn,
        s_vsb, s_vsh, s_vsn,
        N, R, H, S, CHUNK, scaling,
        G: tl.constexpr, D2: tl.constexpr, BN: tl.constexpr, RP: tl.constexpr,
    ):
        """Region A: decode attention over tokens [0, N) with 4-bit K (per-channel/group) and 4-bit V (per-token).

        Grid (B*H, S): one program per (batch, kv-head, chunk). It handles ALL R query heads that share the kv
        head (padded to RP >= 16 rows so tl.dot is legal) and runs an online softmax over its chunk, writing raw
        per-chunk partials (OM, OL, OO) that the tail/merge kernel combines. BN divides the key group so exactly
        one (scale, zero) per channel is loaded per block. The even/odd nibble halves stay separate through the
        dot: s = q_even . k_even^T + q_odd . k_odd^T, which equals the full-dimension dot without de-interleaving.
        """
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_r = tl.arange(0, RP)
        offs_j = tl.arange(0, D2)
        offs_n = tl.arange(0, BN)
        rmask = offs_r < R
        qb = Q + b * s_qb + h * s_qh + offs_r[:, None] * s_qr
        q_e = (tl.load(qb + 2 * offs_j[None, :], mask=rmask[:, None], other=0.0) * scaling).to(tl.float16)
        q_o = (tl.load(qb + 2 * offs_j[None, :] + 1, mask=rmask[:, None], other=0.0) * scaling).to(tl.float16)

        m_i = tl.full([RP], float("-inf"), tl.float32)
        l_i = tl.zeros([RP], tl.float32)
        acc_e = tl.zeros([RP, D2], tl.float32)
        acc_o = tl.zeros([RP, D2], tl.float32)
        start = pid_s * CHUNK
        end = tl.minimum(start + CHUNK, N)
        for n0 in range(start, end, BN):
            n = n0 + offs_n
            nmask = n < end
            g = n0 // G                                   # BN divides G: one key group per block
            kc = tl.load(KC + b * s_kcb + h * s_kch + n[:, None] * s_kcn + offs_j[None, :],
                         mask=nmask[:, None], other=0)
            ksb = KS + b * s_ksb + h * s_ksh + g * s_ksg
            kzb = KZ + b * s_ksb + h * s_ksh + g * s_ksg
            ks_e = tl.load(ksb + 2 * offs_j).to(tl.float32)
            ks_o = tl.load(ksb + 2 * offs_j + 1).to(tl.float32)
            kz_e = tl.load(kzb + 2 * offs_j).to(tl.float32)
            kz_o = tl.load(kzb + 2 * offs_j + 1).to(tl.float32)
            k_e = ((kc & 15).to(tl.float32) * ks_e[None, :] + kz_e[None, :]).to(tl.float16)
            k_o = ((kc >> 4).to(tl.float32) * ks_o[None, :] + kz_o[None, :]).to(tl.float16)
            s = tl.dot(q_e, tl.trans(k_e)) + tl.dot(q_o, tl.trans(k_o))          # [RP, BN] fp32
            s = tl.where(nmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            vc = tl.load(VC + b * s_vcb + h * s_vch + n[:, None] * s_vcn + offs_j[None, :],
                         mask=nmask[:, None], other=0)
            vsc = tl.load(VS + b * s_vsb + h * s_vsh + n * s_vsn, mask=nmask, other=0.0).to(tl.float32)
            vzp = tl.load(VZ + b * s_vsb + h * s_vsh + n * s_vsn, mask=nmask, other=0.0).to(tl.float32)
            v_e = ((vc & 15).to(tl.float32) * vsc[:, None] + vzp[:, None]).to(tl.float16)
            v_o = ((vc >> 4).to(tl.float32) * vsc[:, None] + vzp[:, None]).to(tl.float16)
            pp = p.to(tl.float16)
            acc_e = acc_e * alpha[:, None] + tl.dot(pp, v_e)
            acc_o = acc_o * alpha[:, None] + tl.dot(pp, v_o)
            m_i = m_new
        row = (pid_bh * S + pid_s) * RP + offs_r
        tl.store(OM + row, m_i)
        tl.store(OL + row, l_i)
        ob = OO + row[:, None] * (2 * D2)
        tl.store(ob + 2 * offs_j[None, :], acc_e)
        tl.store(ob + 2 * offs_j[None, :] + 1, acc_o)

    @triton.jit
    def _perchannel_int4_tail_merge_kernel(
        Q, TK, TV, OM, OL, OO, OUT,
        s_qb, s_qh, s_qr, s_tb, s_th, s_tn,
        T, R, H, S, scaling,
        D: tl.constexpr, BT: tl.constexpr, RP: tl.constexpr,
    ):
        """Softmax partial over the full-precision tail (key residual + new token, T <= BT), merged online with
        the S region-A chunk partials, written as the final normalized output. One program per (batch, kv-head)."""
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H
        offs_r = tl.arange(0, RP)
        offs_d = tl.arange(0, D)
        offs_t = tl.arange(0, BT)
        rmask = offs_r < R
        tmask = offs_t < T
        q = tl.load(Q + b * s_qb + h * s_qh + offs_r[:, None] * s_qr + offs_d[None, :], mask=rmask[:, None], other=0.0)
        q = q * scaling
        tb = b * s_tb + h * s_th + offs_t[:, None] * s_tn + offs_d[None, :]
        k = tl.load(TK + tb, mask=tmask[:, None], other=0.0)
        v = tl.load(TV + tb, mask=tmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
        s = tl.where(tmask[None, :], s, float("-inf"))
        m_run = tl.max(s, 1)
        p = tl.exp(s - m_run[:, None])
        l_run = tl.sum(p, 1)
        o_run = tl.dot(p, v, input_precision="ieee")
        for i in range(0, S):
            row = (pid * S + i) * RP + offs_r
            m_s = tl.load(OM + row)
            l_s = tl.load(OL + row)
            o_s = tl.load(OO + row[:, None] * D + offs_d[None, :])
            m_new = tl.maximum(m_run, m_s)
            a = tl.exp(m_run - m_new)
            c = tl.exp(m_s - m_new)
            l_run = l_run * a + l_s * c
            o_run = o_run * a[:, None] + o_s * c[:, None]
            m_run = m_new
        out = o_run / l_run[:, None]
        tl.store(OUT + b * s_qb + h * s_qh + offs_r[:, None] * s_qr + offs_d[None, :], out, mask=rmask[:, None])


def _decode_triton(query, key_codes, key_scale, key_zero, value_codes, value_scale, value_zero,
                   tail_key, tail_value, scale, group_size, chunk=512, block_n=64):
    """GPU path: region-A kernel (raw partials) + tail/merge kernel. query [B,Hq,D] -> [B,Hq,D]."""
    B, Hq, D = query.shape
    H = key_codes.shape[1]
    R = Hq // H
    N = key_codes.shape[2]
    assert group_size % block_n == 0 and chunk % group_size == 0 and D % 2 == 0
    T = tail_key.shape[2]
    assert T <= 128, T
    RP = max(16, 1 << (R - 1).bit_length())
    q = query.reshape(B, H, R, D).float().contiguous()
    dev = query.device
    S = -(-N // chunk) if N else 0
    out = torch.empty_like(q)
    if N:
        OM = torch.empty(B * H, S, RP, device=dev, dtype=torch.float32)
        OL = torch.empty_like(OM)
        OO = torch.empty(B * H, S, RP, D, device=dev, dtype=torch.float32)
        _perchannel_int4_decode_kernel[(B * H, S)](
            q, key_codes, key_scale, key_zero, value_codes, value_scale, value_zero, OM, OL, OO,
            q.stride(0), q.stride(1), q.stride(2),
            key_codes.stride(0), key_codes.stride(1), key_codes.stride(2),
            key_scale.stride(0), key_scale.stride(1), key_scale.stride(2),
            value_codes.stride(0), value_codes.stride(1), value_codes.stride(2),
            value_scale.stride(0), value_scale.stride(1), value_scale.stride(2),
            N, R, H, S, chunk, scale,
            G=group_size, D2=D // 2, BN=block_n, RP=RP,
        )
    else:
        OM = OL = OO = q
    tk = tail_key.float().contiguous()
    tv = tail_value.float().contiguous()
    _perchannel_int4_tail_merge_kernel[(B * H,)](
        q, tk, tv, OM, OL, OO, out,
        q.stride(0), q.stride(1), q.stride(2), tk.stride(0), tk.stride(1), tk.stride(2),
        T, R, H, S, scale, D=D, BT=128, RP=RP,
    )
    return out.reshape(B, Hq, D).to(query.dtype)


# =================================================================================================== dispatcher
def perchannel_int4_decode(query, key_codes, key_scale, key_zero, value_codes, value_scale, value_zero,
                           tail_key, tail_value, scale, group_size=128, backend="auto"):
    """GQA-aware per-channel int4 decode attention. Triton on CUDA/ROCm, torch reference on CPU.

    query [B, Hq, D] (one decode token per sequence) -> [B, Hq, D]. See the module docstring for cache shapes.
    """
    use_triton = (backend == "triton") or (backend == "auto" and _HAS_TRITON and query.is_cuda)
    if use_triton:
        return _decode_triton(query, key_codes, key_scale, key_zero, value_codes, value_scale, value_zero,
                              tail_key, tail_value, scale, group_size)
    return perchannel_int4_decode_torch(query, key_codes, key_scale, key_zero, value_codes, value_scale,
                                        value_zero, tail_key, tail_value, scale, group_size)
