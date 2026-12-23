#!/usr/bin/env python3
"""56 summaries. usage: summarize_56.py <results dir> search|e2e
search: per shape stock ms, best split ms (+config), the fitted rule's pick, speedups; the rule fit table.
e2e:    per census group, stock ROCM_ATTN / + split-KV / AITER unified: TPOT c1, tok/s c8 and c32, GSM8K, J/token,
        activation lines; VERDICT line."""
import glob, json, math, os, sys

R, what = sys.argv[1], sys.argv[2]


def j(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def search():
    d = j(os.path.join(R, "56_search.json"))
    if not d:
        print("VERDICT search: no 56_search.json"); return
    rows, rule = d["rows"], d["rule"]
    k = rule.get("target_programs_per_cu", 2.0)
    shapes = {}
    for r in rows:
        shapes.setdefault(r["shape"], []).append(r)
    bad = [r for r in rows if r["kind"] == "split" and r.get("err") is not None and not r["ok"]]
    print(f"# 56 kernel search ({d.get('device')}, {d.get('cus')} CUs)\n")
    print(f"Rule: segments = pow2(round({k} x CUs / (seqs x kv_heads))), 1 when that is <= 1.5; fit_ok={rule.get('fit_ok')}. "
          f"Configs that failed the correctness check (max abs err >= 3e-2 vs stock): {len(bad)}.\n")
    print("| shape | stock ms | best split ms | best config | x best | rule segments | rule ms | x rule |")
    print("|---|---:|---:|---|---:|---:|---:|---:|")
    xs, xr = [], []
    for sh, rs in shapes.items():
        st = next((x for x in rs if x["kind"] == "stock"), None)
        if not st:
            continue
        sp = [x for x in rs if x["kind"] == "split" and x["ok"]]
        b = min(sp, key=lambda x: x["ms"]) if sp else None
        want = k * d["cus"] / max(1, st["batch"] * st["nkv"])
        s = 1 if want <= 1.5 else max(1, min(64, 1 << int(round(math.log2(want)))))
        c = rule.get("cfg", {}).get(f"{st['hd']}:{s}")
        rm = st["ms"] if s == 1 else next((x["ms"] for x in sp if c and x["segs"] == s and (x["tile"], x["warps"], x["stages"])
                                            == (c["tile"], c["num_warps"], c["num_stages"])), float("nan"))
        bx = st["ms"] / b["ms"] if b else float("nan")
        xs.append(bx); xr.append(st["ms"] / rm if rm == rm else float("nan"))
        bc = f"s={b['segs']} t={b['tile']} w={b['warps']} st={b['stages']}" if b else "-"
        print(f"| {sh} | {st['ms']:.4f} | {b['ms'] if b else float('nan'):.4f} | {bc} | {bx:.2f} | {s} | {rm:.4f} | {st['ms']/rm:.2f} |")
    print("\nRule fit (geomean and worst time vs stock over all shapes, per candidate k):\n")
    for t in rule.get("fit_table", []):
        print(f"- k={t['k']}: geomean {t['geomean_vs_stock']}, worst {t['worst_vs_stock']}")
    ok = [x for x in xr if x == x]
    print(f"\nVERDICT search: rule speedup vs stock kernel geomean x{math.exp(sum(map(math.log, ok))/len(ok)):.2f}, "
          f"max x{max(ok):.2f}, min x{min(ok):.2f} over {len(ok)} shapes" if ok else "\nVERDICT search: no shapes")


def e2e():
    cells = [json.loads(l) for l in open(os.path.join(R, "56_cells.jsonl"))]
    groups = []
    for c in cells:
        if c["group"] not in groups:
            groups.append(c["group"])

    def m(cid):
        o = {}
        for t in ("c1", "c8", "c32"):
            b = j(os.path.join(R, f"56_{cid}_{t}.json")) or {}
            o[t + "_tpot"] = b.get("mean_tpot_ms"); o[t + "_tps"] = b.get("output_throughput")
            o[t + "_j"] = b.get("j_per_out_tok")
        g = j(os.path.join(R, f"56_{cid}_gsm.json")) or {}
        o["gsm"] = g.get("acc")
        try:
            o["act"] = sum(1 for l in open(os.path.join(R, f"56_{cid}.server.log"), errors="ignore") if "VZ56 split-KV active" in l)
            o["fb"] = sum(1 for l in open(os.path.join(R, f"56_{cid}.server.log"), errors="ignore") if "falling back to Triton" in l)
        except Exception:
            o["act"] = o["fb"] = None
        return o

    f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
    print("# 56 end to end: ROCM_ATTN stock vs ROCM_ATTN + split-KV vs AITER unified\n")
    print("| group | c1 TPOT ms stock / split / aiter | c8 tok/s stock / split / aiter | c32 tok/s stock / split / aiter | GSM8K stock / split / aiter | J/tok c1 stock / split | split active lines |")
    print("|---|---|---|---|---|---|---:|")
    wins = []
    for g in groups:
        s, p, a = (m(f"{g}.{x}") for x in ("stock", "split", "aiter"))
        print(f"| {g} | {f(s['c1_tpot'])} / {f(p['c1_tpot'])} / {f(a['c1_tpot'])} | {f(s['c8_tps'],0)} / {f(p['c8_tps'],0)} / {f(a['c8_tps'],0)} | "
              f"{f(s['c32_tps'],0)} / {f(p['c32_tps'],0)} / {f(a['c32_tps'],0)} | {f(s['gsm'],3)} / {f(p['gsm'],3)} / {f(a['gsm'],3)} | "
              f"{f(s['c1_j'],3)} / {f(p['c1_j'],3)} | {p['act']} |")
        if s["c1_tpot"] and p["c1_tpot"]:
            wins.append((g, s["c1_tpot"] / p["c1_tpot"], (p["c1_tpot"] / a["c1_tpot"]) if a["c1_tpot"] else None,
                         (p["c32_tps"] / s["c32_tps"]) if s["c32_tps"] and p["c32_tps"] else None,
                         (p["gsm"] - s["gsm"]) if s["gsm"] is not None and p["gsm"] is not None else None))
    print()
    for g, x, va, c32, dg in wins:
        print(f"- {g}: split-KV c1 x{x:.2f} vs stock; vs AITER {f(va)}x the TPOT; c32 tok/s {f(c32)}x stock; GSM8K delta {f(dg,3)}")
    if wins:
        gm = math.exp(sum(math.log(w[1]) for w in wins) / len(wins))
        c32s = [w[3] for w in wins if w[3]]
        print(f"\nVERDICT e2e: split-KV c1 TPOT geomean x{gm:.2f} vs stock ROCM_ATTN over {len(wins)} groups; "
              f"c32 tok/s vs stock min {min(c32s):.2f}x" if c32s else f"\nVERDICT e2e: split-KV c1 TPOT geomean x{gm:.2f}")
    else:
        print("VERDICT e2e: no comparable cells")


{"search": search, "e2e": e2e}[what]()
