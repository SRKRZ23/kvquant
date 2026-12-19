#!/usr/bin/env python3
"""48 summary: workaround under load (forum t/11159) + --block-size 32 check (#61433 / #75569 Scope).
usage: summarize_48.py <results_dir>"""
import json, os, re, sys

R = sys.argv[1]
ARMS = ["stock_skip0", "aiter_skip0", "patched_skip0", "patched_skip0_bs32"]


def j(p):
    try:
        return json.load(open(os.path.join(R, p)))
    except Exception:
        return None


def log(name):
    try:
        return open(os.path.join(R, f"48_{name}.server.log"), errors="ignore").read()
    except Exception:
        return ""


rows = {}
for a in ARMS:
    t = j(f"48_{a}_c1_32k.json"); c = j(f"48_{a}_c64_2k.json"); L = log(a)
    blk = re.findall(r"attention block size to (\d+)", L)
    rows[a] = {"tpot": t and t.get("mean_tpot_ms"), "tps64": c and c.get("output_throughput"),
               "fail64": c and c.get("failed"), "fallback": L.count("falling back to Triton"),
               "attn_block": blk[0] if blk else None, "served": bool(L)}
ver = open(os.path.join(R, "48_versions.txt")).read().strip() if os.path.exists(os.path.join(R, "48_versions.txt")) else "?"
f = lambda x, d=2: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
out = [f"# 48 owed measurements (vLLM {ver}, Qwen2.5-7B-Instruct, fp8 KV + skip layer 0)", "",
       "| arm | TPOT 32K x1 (ms) | 2K x64 out tok/s | fallback warnings | attention block |", "|---|---|---|---|---|"]
for a in ARMS:
    r = rows[a]
    if not r["served"]:
        out.append(f"| {a} | not run | | | |"); continue
    out.append(f"| {a} | {f(r['tpot'])} | {f(r['tps64'], 1)} | {r['fallback']} | {f(r['attn_block'])} |")
s, w, p, b = (rows[k] for k in ARMS)
v = []
if w["tps64"] and s["tps64"]:
    ref = p["tps64"] or s["tps64"]
    v.append(f"workaround under load: AITER unified {w['tps64']:.0f} tok/s vs stock {s['tps64']:.0f}"
             + (f" vs patched {p['tps64']:.0f}" if p["tps64"] else "") + f" ({w['tps64'] / ref:.2f}x of the best ROCM_ATTN arm)")
if b["served"]:
    v.append(f"block-size 32 + skip0 on #75569: fallback warnings {b['fallback']}, attention block {b['attn_block']}, "
             f"TPOT {f(b['tpot'])} ms vs patched default {f(p['tpot'])} ms -> "
             + ("still falls back (Scope line confirmed)" if b["fallback"] else "NO fallback (Scope line WRONG, correct it)"))
out += ["", "VERDICT 48: " + ("; ".join(v) if v else "no usable arms (see 48_owed.log)")]
print("\n".join(out))
