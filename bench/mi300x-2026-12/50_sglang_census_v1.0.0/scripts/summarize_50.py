#!/usr/bin/env python3
"""SGLang census summary + cross-engine view (vLLM 49 auto vs SGLang default, same model/client). usage: summarize_50.py <dir>"""
import glob, json, os, sys

R = sys.argv[1]
C = {json.load(open(p))["id"]: json.load(open(p)) for p in glob.glob(os.path.join(R, "50_*.cell.json"))}
V = {}
for p in glob.glob(os.path.join(R, "49_*.base.auto.cell.json")):
    c = json.load(open(p)); V[c["model_key"]] = c
ver = open(os.path.join(R, "50_versions.txt")).read().strip() if os.path.exists(os.path.join(R, "50_versions.txt")) else "?"
f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
out = [f"# ROCm Fast-Path Census, SGLang {ver} on MI300X", "", "| cell | picked | TPOT 16K x1 ms | GSM8K | warnings (first) |", "|---|---|---|---|---|"]
groups, finds = {}, []
for k in sorted(C):
    c = C[k]; groups.setdefault(c["group"], []).append(c)
    out.append(f"| {k} | {'/'.join(c.get('picked') or ['-'])} | {'FAILED' if c['serve_failed'] else f(c.get('tpot_ms'))} | "
               f"{f(c.get('gsm_acc'), 3)} | {(c.get('warnings') or ['-'])[0][:120]} |")
for g, cs in groups.items():
    d = next((c for c in cs if c["backend"] == "default" and c.get("tpot_ms")), None)
    ok = [c for c in cs if c.get("tpot_ms") and (c.get("gsm_acc") is None or d is None or d.get("gsm_acc") is None or c["gsm_acc"] >= d["gsm_acc"] - 0.03)]
    if d and ok:
        b = min(ok, key=lambda c: c["tpot_ms"])
        if b is not d and d["tpot_ms"] / b["tpot_ms"] >= 1.25:
            finds.append(f"{g}: default {d['tpot_ms']:.2f} ms vs {b['backend']} {b['tpot_ms']:.2f} ms ({d['tpot_ms'] / b['tpot_ms']:.2f}x)")
out += ["", "## Default backend slower than an alternative (>= 1.25x)", ""] + [f"- {x}" for x in finds or ["none"]]
out += ["", "## Same model, same client: vLLM (49, auto) vs SGLang (default)", "", "| model | vLLM TPOT ms | SGLang TPOT ms | vLLM / SGLang |", "|---|---|---|---|"]
for mk, v in sorted(V.items()):
    s = C.get(f"{mk}.default")
    if s and v.get("tpot_ms") and s.get("tpot_ms"):
        out.append(f"| {v['model']} | {v['tpot_ms']:.2f} | {s['tpot_ms']:.2f} | {v['tpot_ms'] / s['tpot_ms']:.2f}x |")
out += ["", f"VERDICT 50: {len(C)} SGLang cells, {sum(c['serve_failed'] for c in C.values())} failed to serve, {len(finds)} slow defaults"]
print("\n".join(out))
