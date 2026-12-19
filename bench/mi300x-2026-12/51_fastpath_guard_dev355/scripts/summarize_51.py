#!/usr/bin/env python3
"""51 summary: unit test, known-config reasons vs expected, overhead, census coverage. usage: summarize_51.py <dir>"""
import glob, json, os, re, sys

R = sys.argv[1]
EXPECT = {  # tag -> substrings that must appear in the logged reasons (None = no fallback warning expected)
    "q25_base": None, "q25_bs64": ["block size 64"], "q25_skip0": ["not packed"], "ministral": ["sliding window"],
    "phi3mini": ["head size 96"], "graniteh": [""],
}


def rd(p):
    try:
        return open(os.path.join(R, p), errors="ignore").read()
    except Exception:
        return ""


def tpot(*names):
    v = []
    for n in names:
        try:
            v.append(json.load(open(os.path.join(R, n)))["mean_tpot_ms"])
        except Exception:
            pass
    return sum(v) / len(v) if v else None


out = ["# 51 fastpath-guard validation", ""]
pt = re.findall(r"(\d+ passed[^\n]*|\d+ failed[^\n]*)", rd("51_pytest.log"))
out += [f"Unit test (skip reasons == predicate): {pt[-1] if pt else 'not run'}", "",
        "| config (ROCM_ATTN) | served | logged reasons | expected | ok |", "|---|---|---|---|---|"]
ok_all, n_ok = True, 0
for tag, exp in EXPECT.items():
    L = rd(f"51_{tag}.server.log")
    served = "Application startup complete" in L or os.path.exists(os.path.join(R, f"51_{tag}_req.json"))
    w = [m for m in re.findall(r"custom paged attention kernel \((.+?)\), falling back", L)]
    bare = "custom paged attention kernel, falling back" in L
    if not served:
        ok = None
    elif exp is None:
        ok = not w and not bare
    else:
        ok = bool(w) and all(any(e in x for x in w) for e in exp)
    ok_all &= ok is not False; n_ok += bool(ok)
    out.append(f"| {tag} | {'yes' if served else 'no'} | {' / '.join(sorted(set(w))) or ('bare warning (guard not active)' if bare else 'none')} | "
               f"{'no warning' if exp is None else ', '.join(e or 'any reason' for e in exp)} | {'-' if ok is None else ('yes' if ok else 'NO')} |")
g = tpot("51_ovh_guard_c1.json", "51_ovh_guard_c1_r2.json"); s = tpot("51_ovh_stock_c1.json", "51_ovh_stock_c1_r2.json")
out += ["", f"Overhead on the fallback path (qwen25 --block-size 64, 16K x1, mean of 2 runs): guard {g and round(g, 2)} ms vs "
        f"stock {s and round(s, 2)} ms" + (f" ({(g / s - 1) * 100:+.1f}%)" if g and s else "")]
cells = [json.load(open(p)) for p in glob.glob(os.path.join(R, "49_*.cell.json"))]
fb = [c for c in cells if c.get("fallback_warnings") and not c.get("same_as")]
if fb:
    out.append(f"Census (49): {sum(1 for c in fb if c.get('guard_reasons'))}/{len(fb)} fallback cells logged a reason")
out += ["", f"VERDICT 51: unit test {pt[-1] if pt else 'not run'}; known configs {n_ok}/{len(EXPECT)} correct"
        + (f"; overhead {(g / s - 1) * 100:+.1f}%" if g and s else "") + ("" if ok_all else "; MISMATCH, read the table")]
print("\n".join(out))
