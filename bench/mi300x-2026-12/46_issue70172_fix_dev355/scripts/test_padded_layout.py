# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Idea 46 / vllm#70172: native ROCm paged decode on padded and K/V-interleaved cache blocks.

Upstream target: append to tests/kernels/attention/test_prefix_prefill.py. Runs standalone too:
    pytest -q test_padded_layout.py

The same cache contents are stored three ways: packed (one tensor each for K and V), K/V-interleaved per block (what
mixed KV dtypes give: the LBHNC layout) and interleaved with extra padding per block. The decode output must be
bit-identical across layouts, match a float32 torch reference, and (with the fix) come from the native kernel for
every layout.
"""

import math

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops import chunked_prefill_paged_decode as cppd
from vllm.v1.attention.ops.chunked_prefill_paged_decode import (
    chunked_prefill_paged_decode,
)


def _store(packed_k, packed_v, layout: str):
    """Copy packed caches into `layout`; returns (key_cache, value_cache) views."""
    if layout == "packed":
        return packed_k.clone(), packed_v.clone()
    num_blocks = packed_k.shape[0]
    k_numel = packed_k[0].numel()
    v_numel = packed_v[0].numel()
    pad = 0 if layout == "kv_interleaved" else 256  # elements, keeps 16 B alignment
    page = k_numel + v_numel + pad
    raw = torch.zeros(num_blocks, page, dtype=packed_k.dtype, device=packed_k.device)
    key_cache = raw[:, :k_numel].view(packed_k.shape)
    value_cache = raw[:, k_numel : k_numel + v_numel].view(packed_v.shape)
    key_cache.copy_(packed_k)
    value_cache.copy_(packed_v)
    return key_cache, value_cache


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm paged decode")
@pytest.mark.parametrize("layout", ["kv_interleaved", "kv_interleaved_padded"])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(28, 4), (32, 8)])
@torch.inference_mode()
def test_paged_decode_padded_block_stride(
    layout: str,
    block_size: int,
    kv_cache_dtype: str,
    num_heads: int,
    num_kv_heads: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_random_seed(0)
    torch.set_default_device("cuda:0")
    dtype = torch.bfloat16
    head_size = 128
    seq_lens = [1, 17, block_size, block_size + 1, 1000, 4096 + 5]
    num_seqs = len(seq_lens)
    max_blocks = max(math.ceil(s / block_size) for s in seq_lens)
    num_blocks = num_seqs * max_blocks
    cache_dtype = dtype if kv_cache_dtype == "auto" else current_platform.fp8_dtype()
    x = 16 // torch.tensor([], dtype=cache_dtype).element_size()
    query = torch.randn(num_seqs, num_heads, head_size, dtype=dtype)
    packed_k = torch.randn(
        num_blocks, num_kv_heads, head_size // x, block_size, x, dtype=dtype
    ).to(cache_dtype)
    packed_v = torch.randn(num_blocks, num_kv_heads, head_size, block_size, dtype=dtype).to(
        cache_dtype
    )
    key_cache, value_cache = _store(packed_k, packed_v, layout)
    block_table = torch.randperm(num_blocks, dtype=torch.int32).view(num_seqs, -1)
    scale = 1.0 / head_size**0.5
    one = torch.tensor(1.0, dtype=torch.float32)

    native_calls = []
    real_op = cppd.ops.paged_attention_rocm

    def counting_op(*args, **kwargs):
        native_calls.append(1)
        return real_op(*args, **kwargs)

    monkeypatch.setattr(cppd.ops, "paged_attention_rocm", counting_op)

    def run(kc, vc) -> torch.Tensor:
        output = torch.empty_like(query)
        chunked_prefill_paged_decode(
            query=query,
            key=None,
            value=None,
            output=output,
            kv_cache_dtype=kv_cache_dtype,
            key_cache=kc,
            value_cache=vc,
            block_table=block_table,
            query_start_loc=torch.arange(num_seqs + 1, dtype=torch.int32),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            max_seq_len=max(seq_lens),
            max_query_len=1,
            k_scale=one,
            v_scale=one,
        )
        return output

    # float32 reference over the packed cache
    group = num_heads // num_kv_heads
    ref = torch.empty(query.shape, dtype=torch.float32)
    for i, seq_len in enumerate(seq_lens):
        pos = torch.arange(seq_len, device=query.device)
        blk = block_table[i, pos // block_size].long()
        off = pos % block_size
        k = packed_k[blk, :, :, off, :].float().reshape(seq_len, num_kv_heads, head_size)
        v = packed_v[blk, :, :, off].float()
        q = query[i].float().view(num_kv_heads, group, head_size)
        p = torch.einsum("kgd,nkd->kgn", q, k).mul(scale).softmax(dim=-1)
        ref[i] = torch.einsum("kgn,nkd->kgd", p, v).reshape(num_heads, head_size).cpu()

    out_packed = run(*_store(packed_k, packed_v, "packed"))
    calls_packed = len(native_calls)
    out = run(key_cache, value_cache)
    calls_layout = len(native_calls) - calls_packed

    torch.testing.assert_close(out.float(), ref.to(out.device), atol=3e-2, rtol=3e-2)
    # same kernel, same data: the layout must not change a single bit
    torch.testing.assert_close(out, out_packed, atol=0, rtol=0)
    if calls_packed:  # the native kernel serves this shape at all
        assert calls_layout == calls_packed, (
            f"{layout}: decode fell back to Triton ({calls_layout} native calls)"
        )
