#!/usr/bin/env python3
"""Install / remove the split-KV hook in the INSTALLED vLLM inside the container (exact anchor, no git needed).
- copies splitkv.py to vllm/v1/attention/ops/_vz_splitkv.py
- inserts, right before the stock `kernel_paged_attention_2d[` launch in chunked_prefill_paged_decode():
      if _vz56 hook handled it: return
  The hook is a no-op unless the server runs with VZ56_SPLIT=1, so the stock arm and the split arm use the same
  installed file and differ only in that env var.
usage: patch_splitkv.py apply|revert|status|check
  check = the anchor and every local the hook reads exist in this vLLM build (exit 1 if not)."""
import importlib.util, os, re, shutil, sys

ROOT = os.path.dirname(importlib.util.find_spec("vllm").origin)
F = os.path.join(ROOT, "v1", "attention", "ops", "chunked_prefill_paged_decode.py")
MOD = os.path.join(ROOT, "v1", "attention", "ops", "_vz_splitkv.py")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splitkv.py")
MARK = "_vz56_hook"
ANCHOR = re.compile(r"\n(?P<ind>[ \t]+)kernel_paged_attention_2d\[\n")
NEEDED = ["num_seqs", "num_kv_heads", "head_size", "output", "query", "key_cache", "value_cache", "sinks",
          "processed_block_table", "seq_lens", "alibi_slopes", "sm_scale", "k_scale", "v_scale", "output_scale",
          "num_query_heads", "num_queries_per_kv", "num_queries_per_kv_padded", "TRITON_BLOCK_SIZE",
          "real_block_size", "sliding_window", "query_start_loc", "interleaved_v_pack_factor"]


def hook(ind):
    return (f"\n{ind}# {MARK}: split-KV decode experiment (56), active only with VZ56_SPLIT=1\n"
            f"{ind}try:\n{ind}    from vllm.v1.attention.ops import _vz_splitkv as _vz56\n"
            f"{ind}except Exception:\n{ind}    _vz56 = None\n"
            f"{ind}if _vz56 is not None and _vz56.vllm_hook(locals()):\n{ind}    return\n")


def check():
    s = open(F).read()
    probs = []
    if not ANCHOR.search(s):
        probs.append("anchor `kernel_paged_attention_2d[` launch not found")
    fn = s[s.find("def chunked_prefill_paged_decode("):]
    for n in NEEDED:
        if not re.search(r"\b" + re.escape(n) + r"\b", fn):
            probs.append(f"local `{n}` not in chunked_prefill_paged_decode")
    for p in probs:
        print("[56 patch]", p)
    return not probs


def apply():
    s = open(F).read()
    if MARK in s:
        print("[56 patch] already applied"); shutil.copy(SRC, MOD); return True
    if not check():
        return False
    shutil.copy(F, F + ".vz56.bak")
    m = ANCHOR.search(s)
    s = s[: m.start()] + hook(m.group("ind")) + s[m.start():]
    open(F, "w").write(s)
    shutil.copy(SRC, MOD)
    import py_compile
    py_compile.compile(F, doraise=True)
    print("[56 patch] applied:", F)
    return True


def revert():
    if os.path.exists(F + ".vz56.bak"):
        shutil.move(F + ".vz56.bak", F)
    if os.path.exists(MOD):
        os.remove(MOD)
    print("[56 patch] reverted")
    return True


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print("applied" if MARK in open(F).read() else "not applied"); sys.exit(0)
    sys.exit(0 if {"apply": apply, "revert": revert, "check": check}[cmd]() else 1)
