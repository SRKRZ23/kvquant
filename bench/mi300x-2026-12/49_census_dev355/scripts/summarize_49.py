#!/usr/bin/env python3
"""Census summary: 49_summary.md, 49_census.csv, 49_census.html, 49_findings.json.

Finding = a group where the backend vLLM picks by default (auto) decodes slower than the best backend that SERVED
and kept GSM8K accuracy (paired, not worse by more than 2 points or its 95% CI upper bound < 0), by >= 1.25x TPOT.
Also reported: every group whose ROCM_ATTN cell logs the Triton fallback (HIP kernel skipped), with the guard's
reasons vs the reasons expected from the model config (guard check for idea 51), and cells that failed to serve.
usage: summarize_49.py <results_dir>"""
import csv, glob, html, json, os, random, sys

R = sys.argv[1]
SLOW = 1.25


def load_cells():
    cells = {}
    for p in glob.glob(os.path.join(R, "49_*.cell.json")):
        c = json.load(open(p)); cells[c["id"]] = c
    for c in cells.values():          # same_as cells inherit the auto cell's measurements
        if c.get("same_as") and c["same_as"] in cells:
            src = cells[c["same_as"]]
            for k in ("tpot_ms", "tok_s_c32", "gsm_acc", "gsm_correct", "fallback_warnings", "guard_reasons", "picked",
                      "j_per_tok_c1", "j_per_tok_c32", "power_w_c1", "kv_cache_tokens", "max_concurrency"):
                c[k] = src.get(k)
    return cells


def paired(a, b, iters=2000):
    if not a or not b or len(a) != len(b):
        return None
    rng = random.Random(0); n = len(a); d = [b[i] - a[i] for i in range(n)]
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, ms[int(0.025 * iters)], ms[int(0.975 * iters)]


def probe_class(cid):
    p = os.path.join(R, f"49_probe_{cid}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p)); return d.get("attn_class"), (d.get("attn_kernels") or [])[:3]


cells = load_cells()
groups = {}
for c in cells.values():
    groups.setdefault(c["group"], []).append(c)
ver = open(os.path.join(R, "49_versions.txt")).read().split("\n")[0] if os.path.exists(os.path.join(R, "49_versions.txt")) else "?"
guard = "1" in open(os.path.join(R, "49.env")).read() if os.path.exists(os.path.join(R, "49.env")) else False

findings, fallbacks, failed, rows = [], [], [], []
for g, cs in sorted(groups.items()):
    auto = next((c for c in cs if c["backend"] == "auto"), None)
    ok = [c for c in cs if not c.get("serve_failed") and c.get("tpot_ms")]
    for c in cs:
        if c.get("serve_failed"):
            failed.append(c)
    if auto and ok and auto.get("tpot_ms"):
        good = []
        for c in ok:
            pc = paired(auto.get("gsm_correct"), c.get("gsm_correct"))
            acc_ok = pc is None or not (pc[0] < -0.02 and pc[2] < 0)
            good.append((c, acc_ok, pc))
        best = min((x for x in good if x[1]), key=lambda x: x[0]["tpot_ms"], default=None)
        if best and best[0]["id"] != auto["id"] and best[0].get("same_as") != auto["id"]:
            ratio = auto["tpot_ms"] / best[0]["tpot_ms"]
            if ratio >= SLOW:
                findings.append({"group": g, "label": auto["group_label"], "model": auto["model"],
                                 "auto_picked": auto.get("picked"), "auto_tpot": auto["tpot_ms"],
                                 "best_backend": best[0]["backend"], "best_tpot": best[0]["tpot_ms"],
                                 "ratio": round(ratio, 2), "gsm_auto": auto.get("gsm_acc"), "gsm_best": best[0].get("gsm_acc"),
                                 "gsm_paired_diff": best[2] and [round(x, 4) for x in best[2]],
                                 "slow_cell": auto["id"], "best_cell": best[0]["id"],
                                 "auto_fallback": bool(auto.get("fallback_warnings")), "expected": auto["expected"],
                                 "guard_reasons": auto.get("guard_reasons"),
                                 "j_auto": auto.get("j_per_tok_c1"), "j_best": best[0].get("j_per_tok_c1"),
                                 "energy_ratio": round(auto["j_per_tok_c1"] / best[0]["j_per_tok_c1"], 2)
                                 if auto.get("j_per_tok_c1") and best[0].get("j_per_tok_c1") else None})
    ra = next((c for c in cs if c["backend"] == "ROCM_ATTN" or (c["backend"] == "auto" and c.get("picked") == ["ROCM_ATTN"])), None)
    if ra and ra.get("fallback_warnings"):
        fallbacks.append({"group": g, "cell": ra["id"], "expected": ra["expected"], "guard_reasons": ra.get("guard_reasons") or []})
    for c in sorted(cs, key=lambda c: c["backend"]):
        rows.append(c)
findings.sort(key=lambda f: -f["ratio"])
json.dump(findings, open(os.path.join(R, "49_findings.json"), "w"), indent=1)

f2 = lambda x, d=2: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))
with open(os.path.join(R, "49_census.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["cell", "model", "group", "backend", "picked", "served", "tpot_ms", "tok_s_c32", "gsm_acc",
                "fallback_warnings", "guard_reasons", "expected_reasons", "same_as",
                "j_per_tok_c1", "j_per_tok_c32", "power_w_c1", "kv_cache_tokens"])
    for c in rows:
        w.writerow([c["id"], c["model"], c["group_label"], c["backend"], "/".join(c.get("picked") or []),
                    not c.get("serve_failed"), c.get("tpot_ms"), c.get("tok_s_c32"), c.get("gsm_acc"),
                    len(c.get("fallback_warnings") or []), "; ".join(c.get("guard_reasons") or []),
                    "; ".join(c["expected"]), c.get("same_as") or "",
                    c.get("j_per_tok_c1"), c.get("j_per_tok_c32"), c.get("power_w_c1"), c.get("kv_cache_tokens")])

# guard check (idea 51): a fallback with no reason = guard miss; a reason listed for a cell with no fallback = noise
gmiss = [f for f in fallbacks if guard and not f["guard_reasons"]]
out = [f"# ROCm Fast-Path Census, vLLM on MI300X ({ver})", "",
       f"Cells: {len(cells)} ({sum(1 for c in cells.values() if c.get('same_as'))} same as auto, {len(failed)} failed to serve). "
       f"Guard patch: {'applied' if guard else 'not applied'}. Slow = auto TPOT >= {SLOW}x the best backend that kept GSM8K accuracy.", "",
       "## Findings: the default pick is slow", "",
       "| group | auto picked | auto TPOT ms | best backend | best TPOT ms | x | J/token auto/best | GSM8K auto/best | HIP fallback in auto | expected reasons |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for f in findings:
    pc = probe_class(f["slow_cell"])
    out.append(f"| {f['group']} ({f['label']}) | {'/'.join(f['auto_picked'] or ['?'])} | {f2(f['auto_tpot'])} | {f['best_backend']} | "
               f"{f2(f['best_tpot'])} | {f['ratio']} | {f2(f['j_auto'], 3)}/{f2(f['j_best'], 3)} | {f2(f['gsm_auto'], 3)}/{f2(f['gsm_best'], 3)} | "
               f"{'yes' if f['auto_fallback'] else 'no'}{' (' + pc[0] + ')' if pc and pc[0] else ''} | {'; '.join(f['expected']) or '-'} |")
if not findings:
    out.append("| none | | | | | | | | | |")
out += ["", "## ROCM_ATTN skipped its HIP kernel (Triton fallback logged)", "",
        "| group | expected (from config) | guard reasons (from the log) |", "|---|---|---|"]
for f in fallbacks:
    out.append(f"| {f['group']} | {'; '.join(f['expected']) or '-'} | {'; '.join(f['guard_reasons']) or '(none logged)'} |")
idle = json.load(open(os.path.join(R, "49_power_idle.json"))) if os.path.exists(os.path.join(R, "49_power_idle.json")) else {}
caps = sorted({(c["model"], c["group_label"], c.get("kv_cache_tokens"), json.dumps(c.get("max_concurrency")),
                c.get("tpot_ms"), c.get("gsm_acc"), c.get("j_per_tok_c1"),
                (lambda n: f"{n['questions_correct']}/{n['n']} ({n['codes_found']}/{n['codes']} codes)" if n else "-")(c.get("needle")))
               for c in cells.values() if c["backend"] == "auto" and c.get("kv_cache_tokens")})
out += ["", "## Capacity and energy (auto cells)", "",
        f"Idle board power: {idle.get('idle_w', '-')} W ({idle.get('source', 'no power source')}). J/token = board energy during "
        "the bench / output tokens (includes idle draw).", "",
        "| model | config | KV cache tokens | max concurrency at max-model-len | TPOT 16K ms | GSM8K | needles 18K | J/token |", "|---|---|---|---|---|---|---|---|"]
for m, gl, kv, mc, tp, ga, jt, nd in caps:
    mc = json.loads(mc)
    out.append(f"| {m} | {gl} | {kv:,} | {(str(mc['x']) + 'x at ' + str(mc['tokens_per_req'])) if mc else '-'} | {f2(tp)} | {f2(ga, 3)} | {nd} | {f2(jt, 3)} |")
out += ["", "## Failed to serve", ""] + [f"- {c['id']}: {(c.get('errors') or ['?'])[-1][:200]}" for c in failed] + ["",
        "## All cells", "", "| cell | picked | TPOT ms | 2K x32 tok/s | J/token c1 | J/token c32 | GSM8K | fallback | guard reasons |", "|---|---|---|---|---|---|---|---|---|"]
for c in rows:
    out.append(f"| {c['id']}{' (=auto)' if c.get('same_as') else ''} | {'/'.join(c.get('picked') or []) or '-'} | "
               f"{'FAILED' if c.get('serve_failed') else f2(c.get('tpot_ms'))} | {f2(c.get('tok_s_c32'), 0)} | {f2(c.get('j_per_tok_c1'), 3)} | "
               f"{f2(c.get('j_per_tok_c32'), 3)} | {f2(c.get('gsm_acc'), 3)} | "
               f"{len(c.get('fallback_warnings') or [])} | {'; '.join(c.get('guard_reasons') or []) or '-'} |")
nf, ns = len(findings), len(fallbacks)
top = (f"; top: {findings[0]['group']} {findings[0]['ratio']}x ({'/'.join(findings[0]['auto_picked'] or ['?'])} vs {findings[0]['best_backend']}"
       + (f", {findings[0]['energy_ratio']}x energy/token" if findings[0].get("energy_ratio") else "") + ")") if findings else ""
gtxt = f"; guard: {ns - len(gmiss)}/{ns} fallbacks carry a reason" if guard else ""
out += ["", f"VERDICT 49: {nf} slow default picks (>= {SLOW}x){top}; {ns} groups where ROCM_ATTN skips its HIP kernel; "
        f"{len(failed)} cells failed to serve{gtxt}"]
open(os.path.join(R, "49_summary.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

# static HTML (no JS needed): same tables, findings first
def table(head, body):
    return ("<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>" for r in body) + "</tbody></table>")
H = ["<!doctype html><meta charset=utf-8><title>ROCm Fast-Path Census</title><style>body{font:14px/1.45 system-ui,sans-serif;"
     "max-width:1100px;margin:2em auto;padding:0 1em;color:#1f2328}table{border-collapse:collapse;margin:1em 0;width:100%}"
     "th,td{border-bottom:1px solid #d0d7de;padding:4px 8px;text-align:left;font-variant-numeric:tabular-nums}"
     "th{background:#f6f8fa}h1{font-size:22px}h2{font-size:17px;margin-top:2em}.n{color:#57606a}</style>",
     f"<h1>ROCm Fast-Path Census: vLLM on AMD Instinct MI300X</h1><p class=n>{html.escape(ver)}. One MI300X, decode TPOT at ~16K "
     f"context, 1 request; GSM8K first {cells and max((c.get('gsm_n') or 0) for c in cells.values())} questions per cell. "
     f"Slow = default pick &ge; {SLOW}x the best backend that kept accuracy.</p>",
     "<h2>Default pick is slow</h2>", table(["group", "auto picked", "auto TPOT ms", "best backend", "best TPOT ms", "x", "J/token auto / best", "GSM8K auto / best"],
     [[f["group"], "/".join(f["auto_picked"] or []), f2(f["auto_tpot"]), f["best_backend"], f2(f["best_tpot"]), f["ratio"],
       f"{f2(f['j_auto'], 3)} / {f2(f['j_best'], 3)}", f"{f2(f['gsm_auto'], 3)} / {f2(f['gsm_best'], 3)}"] for f in findings] or [["none"] + [""] * 7]),
     "<h2>ROCM_ATTN skipped its HIP kernel</h2>", table(["group", "expected", "logged reasons"],
     [[f["group"], "; ".join(f["expected"]), "; ".join(f["guard_reasons"]) or "-"] for f in fallbacks] or [["none", "", ""]]),
     "<h2>Capacity and energy</h2>", f"<p class=n>Idle board power {idle.get('idle_w', '-')} W. J/token = board energy during the bench / output tokens.</p>",
     table(["model", "config", "KV cache tokens", "max concurrency", "TPOT 16K ms", "GSM8K", "needles 18K", "J/token"],
           [[m, gl, f"{kv:,}", (lambda d: f"{d['x']}x at {d['tokens_per_req']}" if d else "-")(json.loads(mc)), f2(tp), f2(ga, 3), nd, f2(jt, 3)]
           for m, gl, kv, mc, tp, ga, jt, nd in caps] or [["-", "", "", "", "", "", "", ""]]),
     "<h2>All cells</h2>", table(["cell", "picked", "TPOT ms", "2K x32 tok/s", "J/token c1", "J/token c32", "GSM8K", "fallback"],
     [[c["id"] + (" (=auto)" if c.get("same_as") else ""), "/".join(c.get("picked") or []) or "-",
       "FAILED" if c.get("serve_failed") else f2(c.get("tpot_ms")), f2(c.get("tok_s_c32"), 0), f2(c.get("j_per_tok_c1"), 3),
       f2(c.get("j_per_tok_c32"), 3), f2(c.get("gsm_acc"), 3),
       len(c.get("fallback_warnings") or [])] for c in rows])]
open(os.path.join(R, "49_census.html"), "w").write("\n".join(H))
