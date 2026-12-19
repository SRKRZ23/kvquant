#!/usr/bin/env python3
"""Apply / revert the fastpath-guard change (guard.patch, branch rocm-log-paged-attn-skip-reasons) on the INSTALLED
vLLM inside the container, by exact anchor replacement (no git/patch binary needed). Backups: <file>.vzguard.bak.
usage: guard_patch.py apply|revert|status|check"""
import os, shutil, sys

import importlib.util
spec = importlib.util.find_spec("vllm")
ROOT = os.path.dirname(spec.origin)
F_ROCM = os.path.join(ROOT, "platforms", "rocm.py")
F_DEC = os.path.join(ROOT, "v1", "attention", "ops", "chunked_prefill_paged_decode.py")
MARK = "rocm_custom_paged_attention_skip_reasons"

HELPER = '''

def rocm_custom_paged_attention_skip_reasons(
    qtype, head_size, block_size, gqa_ratio, max_seq_len, sliding_window, kv_cache_dtype, alibi_slopes=None, sinks=None
):
    """Why use_rocm_custom_paged_attention() rejects these inputs (empty list exactly when it returns True)."""
    reasons = []
    if not (sliding_window == 0 or sliding_window == (-1, -1)):
        reasons.append("sliding window")
    if qtype not in (torch.half, torch.bfloat16):
        reasons.append(f"query dtype {qtype}")
    if max_seq_len > 128 * 1024:
        reasons.append(f"max_seq_len {max_seq_len} > 131072")
    if sinks is not None:
        reasons.append("attention sinks")
    if on_cdna():
        if head_size not in (64, 128):
            reasons.append(f"head size {head_size} (supported: 64, 128)")
        if block_size not in (16, 32):
            reasons.append(f"block size {block_size} (supported: 16, 32)")
        if not 1 <= gqa_ratio <= 16:
            reasons.append(f"GQA ratio {gqa_ratio} (supported: 1-16)")
        return reasons
    if not _ON_GFX1X:
        reasons.append("unsupported GPU architecture")
    if head_size != 128:
        reasons.append(f"head size {head_size} (supported: 128)")
    if block_size != 16:
        reasons.append(f"block size {block_size} (supported: 16)")
    if not 3 <= gqa_ratio <= 16:
        reasons.append(f"GQA ratio {gqa_ratio} (supported: 3-16)")
    if alibi_slopes is not None:
        reasons.append("ALiBi")
    if kv_cache_dtype != "auto":
        reasons.append(f"KV cache dtype {kv_cache_dtype}")
    return reasons
'''
OLD_W = '''        logger.warning_once(
            "Cannot use ROCm custom paged attention kernel,"
            " falling back to Triton implementation."
        )
'''
NEW_W = '''        _vz_key = (query.dtype, head_size, block_size, num_queries_per_kv, max_seq_len > 128 * 1024, sliding_window,
                   kv_cache_dtype, alibi_slopes is not None, sinks is not None, _VZ_LAYOUT_OK)
        if _vz_key not in _logged_fallbacks:
            _logged_fallbacks.add(_vz_key)
            from vllm.platforms.rocm import rocm_custom_paged_attention_skip_reasons as _vz_reasons
            reasons = _vz_reasons(query.dtype, head_size, block_size, num_queries_per_kv, max_seq_len, sliding_window,
                                  kv_cache_dtype, alibi_slopes, sinks)
            if not is_pow2:
                reasons.append(f"block size {block_size} is not a power of 2")
            if not _VZ_LAYOUT_OK:
                reasons.append("KV cache blocks are not packed (padded or K/V interleaved)")
            logger.warning("Cannot use ROCm custom paged attention kernel (%s), falling back to Triton implementation.",
                           "; ".join(reasons) or "unknown reason")
'''
# the layout predicate's variable name differs between main and the #75569 branch: capture whichever is present
LAYOUT_ANCHORS = ["    has_native_layout = has_native_kv_cache_layout(key_cache, value_cache)\n"]


def apply():
    r, d = open(F_ROCM).read(), open(F_DEC).read()
    if MARK in r or "_logged_fallbacks" in d:
        print("already applied"); return 0
    if "def use_rocm_custom_paged_attention(" not in r or "def _get_backend_priorities(" not in r:
        print("FAIL: rocm.py anchors missing"); return 1
    if d.count(OLD_W) != 1:
        print("FAIL: fallback warning text changed upstream"); return 1
    la = next((a for a in LAYOUT_ANCHORS if a in d), None)
    if not la:
        print("FAIL: layout check anchor missing"); return 1
    for f in (F_ROCM, F_DEC):
        shutil.copy2(f, f + ".vzguard.bak")
    r = r.replace("\n\ndef _get_backend_priorities(", HELPER + "\n\ndef _get_backend_priorities(", 1)
    d = d.replace(la, la + "    _VZ_LAYOUT_OK = has_native_layout\n", 1)
    d = d.replace(OLD_W, NEW_W, 1)
    d = d.replace("logger = init_logger(__name__)\n", "logger = init_logger(__name__)\n_logged_fallbacks = set()\n", 1)
    open(F_ROCM, "w").write(r); open(F_DEC, "w").write(d)
    if os.environ.get("VZ_NO_IMPORTCHECK"):
        print("applied (import check skipped)"); return 0
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-c", "import vllm.platforms.rocm as r, vllm.v1.attention.ops.chunked_prefill_paged_decode as c;"
                               "assert hasattr(r,'rocm_custom_paged_attention_skip_reasons') and hasattr(c,'_logged_fallbacks')"])
    except Exception as e:
        print("FAIL: patched modules do not import, reverting:", e); revert(); return 1
    print("applied"); return 0


def revert():
    n = 0
    for f in (F_ROCM, F_DEC):
        if os.path.exists(f + ".vzguard.bak"):
            shutil.move(f + ".vzguard.bak", f); n += 1
    print(f"reverted {n} files"); return 0


def status():
    print("applied" if MARK in open(F_ROCM).read() else "not applied"); return 0


def check():
    d = open(F_DEC).read()
    ok = d.count(OLD_W) == 1 and any(a in d for a in LAYOUT_ANCHORS) or "_logged_fallbacks" in d
    print("patch target OK" if ok else "patch target CHANGED"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit({"apply": apply, "revert": revert, "status": status, "check": check}[sys.argv[1]]())
