#!/usr/bin/env python3
"""57 summary: GSM8K per arm, how many answers look incoherent, the curl answers, versions; VERDICT."""
import json, os, re, sys
R = sys.argv[1]
def j(p):
    try: return json.load(open(p))
    except Exception: return None
def incoherent(t):
    """crude: very long word repetition or few distinct words, or no digits at all in a long answer"""
    w = re.findall(r"[A-Za-z']+", t)
    if len(w) < 20: return False
    rep = max((sum(1 for i in range(len(w) - 3) if w[i:i+4] == w[k:k+4]) for k in range(0, min(len(w) - 3, 60), 5)), default=0)
    return len(set(w)) / len(w) < 0.25 or rep >= 6
ver = ("".join(l for l in open(os.path.join(R, "57_versions.txt")) if "libtinfo" not in l).strip() if os.path.exists(os.path.join(R, "57_versions.txt")) else "?")
print(f"# 57 SGLang recheck for sgl-project/sglang#59561 (sglang {ver})\n")
print("| arm | GSM8K | answers | incoherent (heuristic) | first answer (start) |\n|---|---:|---:|---:|---|")
acc = {}
for arm in ("phi3mini.aiter", "phi3mini.triton", "phi3mini.aiter_nograph", "phi2.aiter", "phi2.triton", "qwen25.aiter"):
    g = j(os.path.join(R, f"57_{arm}_gsm.json"))
    if not g:
        print(f"| {arm} | - | - | - | not served |"); continue
    ans = [a["out"] for a in g.get("answers", [])] or g.get("samples", [])
    bad = sum(incoherent(a) for a in ans)
    acc[arm] = g["acc"]
    first = (ans[0][:90] if ans else "").replace("\n", " ").replace("|", "/")
    print(f"| {arm} | {g['acc']:.3f} | {len(ans)} | {bad} | {first} |")
for arm in ("phi3mini.aiter", "phi3mini.triton"):
    c = j(os.path.join(R, f"57_{arm}_curl.json"))
    if c:
        t = c["choices"][0]["message"]["content"]
        print(f"\nCurl from the issue, {arm}:\n```\n{t[:600]}\n```")
p3a, p3t = acc.get("phi3mini.aiter"), acc.get("phi3mini.triton")
if p3a is None or p3t is None:
    print("\nVERDICT: phi3 arms incomplete")
else:
    still = p3a < p3t - 0.2
    print(f"\nVERDICT: Phi-3-mini aiter {p3a:.3f} vs triton {p3t:.3f} on {ver} -> {'STILL BROKEN' if still else 'FIXED or not reproduced'}; "
          f"aiter no-graph {acc.get('phi3mini.aiter_nograph')}, phi-2 aiter/triton {acc.get('phi2.aiter')}/{acc.get('phi2.triton')}, "
          f"qwen2.5 aiter {acc.get('qwen25.aiter')}")
