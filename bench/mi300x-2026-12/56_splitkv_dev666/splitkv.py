"""Split-KV (flash-decoding) variant of vLLM's ROCm Triton fallback decode kernel.

vLLM's `kernel_paged_attention_2d` (vllm/v1/attention/ops/chunked_prefill_paged_decode.py) runs one program per
(sequence, KV head). With 1 request and 8 KV heads that is 8 programs on a 304-CU MI300X, so a long-context decode
step is latency bound on a handful of CUs. This module splits each sequence's KV tiles into NUM_SEGMENTS chunks
(grid = seqs x kv_heads x segments), writes per-segment (max, sum, unnormalized acc), and a second kernel merges the
segments per query head. The per-tile math is copied from the 2D kernel (same masks, fp8 dequant, sliding window,
ALiBi, interleaved V), so a 1-segment run is the 2D kernel plus a merge.

Graph safety: the segment count depends only on (num_seqs, num_kv_heads, head size) -- static for a captured batch
size -- and each program computes its tile range from seq_len at run time.

Only used on CDNA (gfx9). gfx115x keeps the stock path (SINGLE_BLOCK_TILE is not implemented here).
"""
import json
import math
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _cdiv(x, y):
    return (x + y - 1) // y


@triton.jit
def vz_splitkv_segment_kernel(
    seg_acc_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_MAX, HEAD_SIZE_PADDED] fp32
    seg_m_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_MAX] fp32
    seg_l_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_MAX] fp32
    query_ptr,
    key_cache_ptr,  # [num_blks, num_kv_heads, head_size // x, blk_size, x]
    value_cache_ptr,  # [num_blks, num_kv_heads, head_size, blk_size]
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    scale,
    k_scale,
    v_scale,
    num_segments,  # runtime int, <= NUM_SEGMENTS_MAX
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    num_queries_per_kv_padded: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    PHYSICAL_BLOCK_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    USE_ALIBI_SLOPES: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    x: tl.constexpr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.int64,
    stride_k_cache_4: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.int64,
    query_start_len_ptr,
    INTERLEAVED_V_PACK_FACTOR: tl.constexpr,
    seg_stride,  # runtime: NUM_SEGMENTS_MAX of the buffers (runtime so the search does not recompile per segment count)
    EVEN_N: tl.constexpr = False,  # 63: caller guarantees every seq_len % BLOCK_SIZE == 0 and no sliding window
    EVEN_D: tl.constexpr = False,  # 63: caller guarantees HEAD_SIZE == HEAD_SIZE_PADDED
):
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    seg_idx = tl.program_id(2)

    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    if q_stop - q_start != 1:
        return

    query_head_idx = kv_head_idx * num_queries_per_kv + tl.arange(0, num_queries_per_kv_padded)
    head_mask = query_head_idx < (kv_head_idx + 1) * num_queries_per_kv
    head_mask = head_mask & (query_head_idx < num_query_heads)
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

    query_offset = q_start * query_stride_0 + query_head_idx[:, None] * query_stride_1
    if EVEN_D:
        Q = tl.load(query_ptr + query_offset + tl.arange(0, HEAD_SIZE_PADDED)[None, :], mask=head_mask[:, None], other=0.0)
    else:
        Q = tl.load(
            query_ptr + query_offset + tl.arange(0, HEAD_SIZE_PADDED)[None, :],
            mask=dim_mask[None, :] & head_mask[:, None],
            other=0.0,
        )
    block_table_offset = seq_idx * block_table_stride

    M = tl.full([num_queries_per_kv_padded], float("-inf"), dtype=tl.float32)
    L = tl.zeros([num_queries_per_kv_padded], dtype=tl.float32)
    acc = tl.zeros([num_queries_per_kv_padded, HEAD_SIZE_PADDED], dtype=tl.float32)

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(alibi_slopes_ptr + query_head_idx, mask=head_mask, other=0.0)

    num_blocks = _cdiv(seq_len, BLOCK_SIZE)
    if SLIDING_WINDOW > 0:
        start_block = tl.maximum(seq_len - SLIDING_WINDOW, 0) // BLOCK_SIZE
    else:
        start_block = 0
    tiles_per_seg = _cdiv(num_blocks - start_block, num_segments)
    seg_begin = start_block + seg_idx * tiles_per_seg
    seg_end = tl.minimum(seg_begin + tiles_per_seg, num_blocks)

    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    for j in range(seg_begin, seg_end):
        start_n = j * BLOCK_SIZE
        abs_token_idx = start_n + offs_n
        l_block_idx = abs_token_idx // PHYSICAL_BLOCK_SIZE
        p_block_idx = tl.load(block_tables_ptr + block_table_offset + l_block_idx)
        internal_offsets = abs_token_idx % PHYSICAL_BLOCK_SIZE

        k_offset = (
            p_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_1
            + (offs_d[:, None] // x) * stride_k_cache_2
            + internal_offsets[None, :] * stride_k_cache_3
            + (offs_d[:, None] % x) * stride_k_cache_4
        )
        if INTERLEAVED_V_PACK_FACTOR > 0:
            v_offset = (
                p_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_1
                + (internal_offsets[:, None] // INTERLEAVED_V_PACK_FACTOR) * HEAD_SIZE * INTERLEAVED_V_PACK_FACTOR
                + offs_d[None, :] * INTERLEAVED_V_PACK_FACTOR
                + (internal_offsets[:, None] % INTERLEAVED_V_PACK_FACTOR)
            )
        else:
            v_offset = (
                p_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_1
                + offs_d[None, :] * stride_v_cache_2
                + internal_offsets[:, None] * stride_v_cache_3
            )

        if EVEN_N and EVEN_D:
            K_load = tl.load(key_cache_ptr + k_offset, eviction_policy="evict_last")
            V_load = tl.load(value_cache_ptr + v_offset, eviction_policy="evict_last")
        elif (not EVEN_N) and j == num_blocks - 1:
            kv_load_mask = abs_token_idx < seq_len
            K_load = tl.load(key_cache_ptr + k_offset, mask=dim_mask[:, None] & kv_load_mask[None, :], other=0.0,
                             eviction_policy="evict_last")
            V_load = tl.load(value_cache_ptr + v_offset, mask=dim_mask[None, :] & kv_load_mask[:, None], other=0.0,
                             eviction_policy="evict_last")
        else:
            K_load = tl.load(key_cache_ptr + k_offset, mask=dim_mask[:, None], other=0.0, eviction_policy="evict_last")
            V_load = tl.load(value_cache_ptr + v_offset, mask=dim_mask[None, :], other=0.0, eviction_policy="evict_last")

        if K_load.dtype.is_fp8():
            K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype)
        else:
            K = K_load
        if V_load.dtype.is_fp8():
            V = (V_load.to(tl.float32) * tl.load(v_scale)).to(Q.dtype)
        else:
            V = V_load

        seq_offset = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        qk = scale * tl.dot(Q, K)
        if EVEN_N:
            S = tl.where(head_mask[:, None], qk, float("-inf"))
        else:
            boundary = tl.full([BLOCK_SIZE], seq_len, dtype=tl.int32)
            seq_mask = seq_offset[None, :] < boundary
            S = tl.where(head_mask[:, None] & seq_mask, qk, float("-inf"))
        context_len = seq_len - 1
        if SLIDING_WINDOW > 0:
            S = tl.where((context_len - seq_offset) < SLIDING_WINDOW, S, -10000)
        if USE_ALIBI_SLOPES:
            S += alibi_slope[:, None] * (seq_offset - context_len)

        m_j = tl.maximum(M, tl.max(S, axis=1))
        p = tl.exp(S - m_j[:, None])
        p = tl.where(m_j[:, None] == float("-inf"), 0.0, p)
        l_j = tl.sum(p, axis=1)
        alpha = tl.exp(M - m_j)
        alpha = tl.where(float("-inf") == M, 0.0, alpha)
        acc = acc * alpha[:, None]
        L = L * alpha + l_j
        M = m_j
        acc += tl.dot(p.to(V.dtype), V)

    seg_row = (seq_idx * num_query_heads + query_head_idx) * seg_stride + seg_idx
    tl.store(seg_m_ptr + seg_row, M, mask=head_mask)
    tl.store(seg_l_ptr + seg_row, L, mask=head_mask)
    tl.store(seg_acc_ptr + seg_row[:, None] * HEAD_SIZE_PADDED + offs_d[None, :], acc, mask=head_mask[:, None])


@triton.jit
def vz_splitkv_reduce_kernel(
    output_ptr,
    seg_acc_ptr,
    seg_m_ptr,
    seg_l_ptr,
    sink_ptr,
    query_start_len_ptr,
    out_scale_inv,
    num_segments,
    output_stride_0: tl.int64,
    output_stride_1,
    num_query_heads: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    NUM_SEGMENTS_MAX: tl.constexpr,
    USE_SINKS: tl.constexpr,
    USE_FP8: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    qh = tl.program_id(1)
    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    if q_stop - q_start != 1:
        return
    offs_s = tl.arange(0, NUM_SEGMENTS_MAX)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    seg_mask = offs_s < num_segments
    row = (seq_idx * num_query_heads + qh) * NUM_SEGMENTS_MAX
    m = tl.load(seg_m_ptr + row + offs_s, mask=seg_mask, other=float("-inf"))
    l = tl.load(seg_l_ptr + row + offs_s, mask=seg_mask, other=0.0)
    m_max = tl.max(m, axis=0)
    if USE_SINKS:
        sink = tl.load(sink_ptr + qh).to(tl.float32)
        m_max = tl.maximum(m_max, sink)
    w = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_max))
    L = tl.sum(l * w, axis=0)
    if USE_SINKS:
        L += tl.where(sink == float("-inf"), 0.0, tl.exp(sink - m_max))
    a = tl.load(seg_acc_ptr + (row + offs_s)[:, None] * HEAD_SIZE_PADDED + offs_d[None, :],
                mask=seg_mask[:, None], other=0.0)
    acc = tl.sum(a * w[:, None], axis=0)
    acc = acc / (L + 1e-10)
    if USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)
    tl.store(output_ptr + q_start * output_stride_0 + qh * output_stride_1 + offs_d, acc, mask=offs_d < HEAD_SIZE)


def _cu_count():
    try:
        return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    except Exception:
        return 304


# ---------------------------------------------------------------------------------------------------------------
# Rule: how many segments, and which launch config. Defaults are a first guess; 56/search.py fits the real rule on
# the GPU and writes it to $VZ56_RULE (json), which this module reads once.
_RULE = None
_SEEN = set()


def rule():
    global _RULE
    if _RULE is None:
        _RULE = {"target_programs_per_cu": 2.0, "max_segments": 64, "min_tiles_per_segment": 4, "cfg": {}}
        p = os.environ.get("VZ56_RULE")
        if p and os.path.exists(p):
            try:
                _RULE.update(json.load(open(p)))
            except Exception:
                pass
    return _RULE


def choose_segments(num_seqs, num_kv_heads, max_seq_len=None, block=16):
    """Segments so that seqs x kv_heads x segments ~ target_programs_per_cu x CUs, as a power of 2. Depends only on
    static launch shape (graph safe); max_seq_len is used only by the microbenchmark, never in serving."""
    r = rule()
    progs = max(1, num_seqs * num_kv_heads)
    want = r["target_programs_per_cu"] * _cu_count() / progs
    if want <= 1.5:
        return 1
    s = 1 << int(round(math.log2(want)))
    s = max(1, min(s, int(r["max_segments"])))
    if max_seq_len:
        tiles = max(1, max_seq_len // block)
        s = max(1, min(s, tiles // max(1, int(r["min_tiles_per_segment"]))))
        s = 1 << int(math.log2(s)) if s > 1 else 1
    return s


def launch_cfg(head_size, num_segments):
    """(tile, num_warps, num_stages) from the fitted rule, keyed by head size and segment count, or None."""
    c = rule().get("cfg", {})
    return c.get(f"{head_size}:{num_segments}") or c.get(f"{head_size}:*")


def splitkv_decode(*, output, query, key_cache, value_cache, sinks, block_table, seq_lens, alibi_slopes, scale,
                   k_scale, v_scale, output_scale, num_query_heads, num_queries_per_kv, num_queries_per_kv_padded,
                   tile, physical_block_size, head_size, sliding_window, query_start_loc, interleaved_v_pack_factor,
                   num_segments, num_warps=None, num_stages=None, fp8_min=-240.0, fp8_max=240.0, even=False):
    num_seqs = len(seq_lens)
    num_kv_heads = num_query_heads // num_queries_per_kv
    hp = triton.next_power_of_2(head_size)
    smax = triton.next_power_of_2(max(1, num_segments))
    dev = output.device
    seg_acc = torch.empty((num_seqs, num_query_heads, smax, hp), dtype=torch.float32, device=dev)
    seg_m = torch.empty((num_seqs, num_query_heads, smax), dtype=torch.float32, device=dev)
    seg_l = torch.empty((num_seqs, num_query_heads, smax), dtype=torch.float32, device=dev)
    kw = {}
    if num_warps:
        kw["num_warps"] = num_warps
    if num_stages:
        kw["num_stages"] = num_stages
    vz_splitkv_segment_kernel[(num_seqs, num_kv_heads, num_segments)](
        seg_acc, seg_m, seg_l, query, key_cache, value_cache, block_table, seq_lens, alibi_slopes,
        scale, k_scale, v_scale, num_segments,
        num_query_heads=num_query_heads, num_queries_per_kv=num_queries_per_kv,
        num_queries_per_kv_padded=num_queries_per_kv_padded, block_table_stride=block_table.stride(0),
        query_stride_0=query.stride(0), query_stride_1=query.stride(1),
        BLOCK_SIZE=tile, PHYSICAL_BLOCK_SIZE=physical_block_size, HEAD_SIZE=head_size, HEAD_SIZE_PADDED=hp,
        USE_ALIBI_SLOPES=alibi_slopes is not None, SLIDING_WINDOW=sliding_window, x=key_cache.shape[4],
        stride_k_cache_0=key_cache.stride(0), stride_k_cache_1=key_cache.stride(1),
        stride_k_cache_2=key_cache.stride(2), stride_k_cache_3=key_cache.stride(3),
        stride_k_cache_4=key_cache.stride(4), stride_v_cache_0=value_cache.stride(0),
        stride_v_cache_1=value_cache.stride(1), stride_v_cache_2=value_cache.stride(2),
        stride_v_cache_3=value_cache.stride(3), query_start_len_ptr=query_start_loc,
        INTERLEAVED_V_PACK_FACTOR=interleaved_v_pack_factor, seg_stride=smax,
        EVEN_N=bool(even) and sliding_window <= 0, EVEN_D=bool(even) and head_size == hp, **kw)
    vz_splitkv_reduce_kernel[(num_seqs, num_query_heads)](
        output, seg_acc, seg_m, seg_l, sinks, query_start_loc,
        (1.0 / output_scale) if output_scale is not None else 1.0, num_segments,
        output_stride_0=output.stride(0), output_stride_1=output.stride(1), num_query_heads=num_query_heads,
        HEAD_SIZE=head_size, HEAD_SIZE_PADDED=hp, NUM_SEGMENTS_MAX=smax, USE_SINKS=sinks is not None,
        USE_FP8=output_scale is not None, FP8_MIN=fp8_min, FP8_MAX=fp8_max)


def vllm_hook(L):
    """Called from the patched chunked_prefill_paged_decode with its locals(), right before the stock 2D launch.
    Returns True if it handled the call (split-KV), False to let the stock kernel run. Enabled by VZ56_SPLIT=1."""
    if os.environ.get("VZ56_SPLIT", "0") != "1":
        return False
    if L.get("single_block_tile"):
        return False
    try:
        from vllm.platforms.rocm import on_gfx9
        if not on_gfx9():
            return False
    except Exception:
        pass
    num_seqs, nkv, hs = L["num_seqs"], L["num_kv_heads"], L["head_size"]
    s = choose_segments(num_seqs, nkv)
    if s <= 1:
        return False
    cfg = launch_cfg(hs, s) or {}
    key = (num_seqs, nkv, hs, s)
    if key not in _SEEN:
        _SEEN.add(key)
        import sys
        print(f"VZ56 split-KV active: seqs={num_seqs} kv_heads={nkv} head={hs} segments={s} cfg={cfg}", file=sys.stderr, flush=True)
    os_ = L.get("output_scale")
    import vllm.v1.attention.ops.chunked_prefill_paged_decode as m
    splitkv_decode(
        output=L["output"], query=L["query"], key_cache=L["key_cache"], value_cache=L["value_cache"],
        sinks=L["sinks"], block_table=L["processed_block_table"], seq_lens=L["seq_lens"],
        alibi_slopes=L["alibi_slopes"], scale=L["sm_scale"], k_scale=L["k_scale"], v_scale=L["v_scale"],
        output_scale=os_, num_query_heads=L["num_query_heads"], num_queries_per_kv=L["num_queries_per_kv"],
        num_queries_per_kv_padded=L["num_queries_per_kv_padded"], tile=cfg.get("tile", L["TRITON_BLOCK_SIZE"]),
        physical_block_size=L["real_block_size"], head_size=hs, sliding_window=L["sliding_window"],
        query_start_loc=L["query_start_loc"], interleaved_v_pack_factor=L["interleaved_v_pack_factor"],
        num_segments=s, num_warps=cfg.get("num_warps"), num_stages=cfg.get("num_stages"),
        fp8_min=float(m.float8_info.min), fp8_max=float(m.float8_info.max))
    return True
