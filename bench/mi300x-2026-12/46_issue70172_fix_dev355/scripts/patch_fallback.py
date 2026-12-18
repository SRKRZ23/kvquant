"""Apply / revert / check the idea-46 fix in the INSTALLED vLLM (inside the container).

The fix (candidate upstream PR, closes vllm#70172): the native ROCm paged-attention decode kernel reads the block
and head strides from the cache tensors (csrc/rocm/attention_kernels.cuh: kv_block_stride = key_cache.stride(0),
kv_head_stride = key_cache.stride(1), int64 block offsets). It only needs each (block, head) slice to be packed.
`chunked_prefill_paged_decode` instead requires a fully packed cache (`has_native_kv_cache_layout`), so any padded
or K/V-interleaved block layout (mixed KV dtypes via --kv-cache-dtype-skip-layers -> LBHNC layout) drops decode to
the Triton fallback (~13x slower at 32K). The fix relaxes only the DECODE gate; the cache WRITE path is unchanged
(rocm_attn keeps the stride-aware Triton writer for non-packed layouts).

usage: python3 patch_fallback.py apply|revert|check|status
Exit 0 on success. `check` = target text present (dry run). Text-based with asserts, so a moved upstream file fails
loudly instead of silently half-patching.
"""
import importlib.util
import os
import shutil
import sys

MARK = "# VZ46_PATCH"

OLD_GATE = """    has_native_layout = has_native_kv_cache_layout(key_cache, value_cache)
    # Force Triton for non-standard blocks like Qwen3's 544 and for
    # stride-padded hybrid layouts. The latter use reshape_and_cache_flash
    # during cache update, so keep decode on the matching stride-aware path.
    is_pow2 = block_size > 0 and (block_size & (block_size - 1) == 0)
    if not is_pow2 or not has_native_layout:
        use_custom = False
"""

NEW_GATE = """    # Force Triton for non-standard blocks like Qwen3's 544 and for cache
    # layouts the native kernel cannot address. Padded or K/V-interleaved
    # blocks (mixed KV dtypes, stride-padded hybrid pages) are fine: the kernel
    # takes the block and head strides from the cache tensors.
    is_pow2 = block_size > 0 and (block_size & (block_size - 1) == 0)
    if not is_pow2 or not has_kernel_compatible_kv_cache_layout(  """ + MARK + """
        key_cache, value_cache
    ):
        use_custom = False
"""

OLD_FUNC_END = """    return (
        key_cache.stride(0) == key_cache.shape[1:].numel()
        and value_cache.stride(0) == value_cache.shape[1:].numel()
    )
"""

NEW_FUNC = OLD_FUNC_END + '''

def has_kernel_compatible_kv_cache_layout(  ''' + MARK + '''
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> bool:
    """Return whether the native ROCm paged-attention kernel can read the cache.

    The kernel takes the block and head strides from ``key_cache`` and uses the
    same strides for ``value_cache``; within one head of one block it expects
    packed data. A padded block stride (several KV dtypes sharing one block
    pool, or K and V stored in the same page) therefore still works, unlike
    the fully packed layout that ``has_native_kv_cache_layout`` checks for the
    native cache writer.
    """
    if key_cache.dim() != 5 or value_cache.dim() < 4:
        return False
    block_stride, head_stride = key_cache.stride(0), key_cache.stride(1)
    if value_cache.stride(0) != block_stride or value_cache.stride(1) != head_stride:
        return False
    # The kernel receives both strides as 32-bit ints and loads 16 bytes at a time.
    if block_stride >= 2**31 or head_stride >= 2**31:
        return False
    if (block_stride * key_cache.element_size()) % 16 or (
        head_stride * key_cache.element_size()
    ) % 16:
        return False
    return bool(key_cache[0, 0].is_contiguous() and value_cache[0, 0].is_contiguous())
'''


def target():
    if os.environ.get("VZ46_TARGET"):  # Mac selftest on a copy of the upstream file
        return os.environ["VZ46_TARGET"]
    spec = importlib.util.find_spec("vllm")
    root = os.path.dirname(spec.origin)
    return os.path.join(root, "v1", "attention", "ops", "chunked_prefill_paged_decode.py")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    p = target(); bak = p + ".vz46.orig"
    src = open(p).read()
    patched = MARK in src
    if cmd == "status":
        print(f"VZ46 {'PATCHED' if patched else 'STOCK'} {p}"); return 0
    if cmd == "check":
        ok = patched or (src.count(OLD_GATE) == 1 and src.count(OLD_FUNC_END) == 1)
        print(f"VZ46 CHECK {'OK' if ok else 'FAIL (upstream text moved)'} patched={patched} {p}"); return 0 if ok else 1
    if cmd == "apply":
        if patched:
            print("VZ46 already patched"); return 0
        assert src.count(OLD_GATE) == 1, "decode gate text not found exactly once"
        assert src.count(OLD_FUNC_END) == 1, "has_native_kv_cache_layout body not found exactly once"
        if not os.path.exists(bak):
            shutil.copy2(p, bak)
        new = src.replace(OLD_FUNC_END, NEW_FUNC, 1).replace(OLD_GATE, NEW_GATE, 1)
        open(p, "w").write(new)
        # byte-compile to catch a syntax slip now, not at engine start
        import py_compile
        py_compile.compile(p, doraise=True)
        print(f"VZ46 APPLIED {p}"); return 0
    if cmd == "revert":
        if os.path.exists(bak):
            shutil.copy2(bak, p); print(f"VZ46 REVERTED {p}"); return 0
        if not patched:
            print("VZ46 already stock"); return 0
        print("VZ46 REVERT FAILED: no backup"); return 1
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main())
