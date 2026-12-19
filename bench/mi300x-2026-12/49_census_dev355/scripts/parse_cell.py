#!/usr/bin/env python3
"""Parse one census cell: server log + bench JSONs + GSM8K JSON -> 49_<id>.cell.json (prints a RESULT line).
usage: parse_cell.py <results_dir> '<cell json>' [serve_failed 0|1] [same_as=<cell id>]"""
import json, os, re, sys

R, C = sys.argv[1], json.loads(sys.argv[2])
serve_failed = len(sys.argv) > 3 and sys.argv[3] == "1"
same_as = sys.argv[4].split("=", 1)[1] if len(sys.argv) > 4 and sys.argv[4].startswith("same_as=") else None
cid = C["id"]
PFX = os.environ.get("VZ_CELL_PREFIX", "49")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def j(name):
    try:
        return json.load(open(os.path.join(R, name)))
    except Exception:
        return None


def parse_log(text):
    text = ANSI.sub("", text)
    lines = text.splitlines()
    backends, in_table = [], False
    for ln in lines:
        if "Backends selected for" in ln:
            in_table, backends = True, []
            continue
        if in_table:
            if "| count |" in ln:
                continue
            m = re.search(r"\]\s+(\w+)\s+\|\s+(\d+)\s+\|\s+([^|]+?)\s+\|\s+(.*)$", ln)
            if m and m.group(1) != "layer":
                backends.append({"kind": m.group(1), "count": int(m.group(2)), "backend": m.group(3).strip(),
                                 "modules": m.group(4).strip()[:120]})
            elif not m:
                in_table = False
    # older builds: "Using XXX backend" lines
    if not backends:
        for m in re.finditer(r"Using (?:AttentionBackendEnum\.)?([A-Z_]+) (?:attention )?backend", text):
            backends.append({"kind": "attention", "count": None, "backend": m.group(1), "modules": ""})
    fb = [l.split("WARNING", 1)[-1].strip()[:400] for l in lines if "falling back to Triton" in l and "queue-intercept" not in l]
    reasons = []
    for l in fb:   # guard patch (51) adds "(reason; reason)" after "kernel"
        m = re.search(r"attention kernel \((.+?)\), falling back", l)
        if m:
            reasons += [x.strip() for x in m.group(1).split(";")]
    blk = re.findall(r"Setting (?:attention|kv cache) block size to (\d+)[^\n]*", text)
    other_fb = sorted({l.strip()[:200] for l in lines if re.search(r"(?i)fall(ing)? ?back|not supported|unsupported", l)
                       and "falling back to Triton" not in l and "queue-intercept" not in l})[:12]
    errs = [l.strip()[:300] for l in lines if re.search(r"(Error|Exception|Traceback|RuntimeError|ValueError)", l)][-6:]
    picked = sorted({b["backend"].split(" [")[0] for b in backends if b["kind"] == "attention"}) or None
    kv = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text)
    mc = re.findall(r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x", text)
    return {"backends": backends, "picked": picked, "fallback_warnings": fb, "guard_reasons": sorted(set(reasons)),
            "block_lines": blk, "other_fallback_lines": other_fb, "errors": errs,
            "kv_cache_tokens": int(kv[-1].replace(",", "")) if kv else None,
            "max_concurrency": {"tokens_per_req": int(mc[-1][0].replace(",", "")), "x": float(mc[-1][1])} if mc else None}


logp = os.path.join(R, f"{PFX}_{cid}.server.log")
L = parse_log(open(logp, errors="ignore").read()) if os.path.exists(logp) else {}
t = j(f"{PFX}_{cid}_c1.json"); thr = j(f"{PFX}_{cid}_c32.json"); g = j(f"{PFX}_{cid}_gsm.json")
nd = j(f"{PFX}_{cid}_needle.json")
needle = None
if nd and nd.get("rows"):
    hits = sum(sum(bool(h) for h in (r.get("hits") or [])) for r in nd["rows"])
    needle = {"questions_correct": sum(bool(r.get("correct")) for r in nd["rows"]), "n": len(nd["rows"]),
              "codes_found": hits, "codes": len(nd["rows"]) * (nd.get("k") or 4), "ctx": nd.get("ctx")}
gacc = None
if g and g.get("n"):
    gacc = None if g.get("errors", 0) >= g["n"] * 0.5 else g.get("acc")
cell = dict(C, serve_failed=serve_failed, same_as=same_as, **L,
            tpot_ms=t and t.get("mean_tpot_ms"), tpot_p99_ms=t and t.get("p99_tpot_ms"), ttft_ms=t and t.get("mean_ttft_ms"),
            bench_failed=t and t.get("failed"), tok_s_c32=thr and thr.get("output_throughput"),
            gsm_n=g and g.get("n"), gsm_acc=gacc, gsm_errors=g and g.get("errors"),
            gsm_correct=g and g.get("correct"),
            power_w_c1=t and t.get("power_avg_w"), j_per_tok_c1=t and t.get("j_per_out_tok"),
            power_w_c32=thr and thr.get("power_avg_w"), j_per_tok_c32=thr and thr.get("j_per_out_tok"), needle=needle)
json.dump(cell, open(os.path.join(R, f"{PFX}_{cid}.cell.json"), "w"), indent=1)
print("RESULT VZ49_CELL", json.dumps({k: cell.get(k) for k in ("id", "serve_failed", "same_as", "picked", "tpot_ms",
                                                                  "tok_s_c32", "gsm_acc", "j_per_tok_c1",
                                                                  "kv_cache_tokens")}),
      "fallback:", len(cell.get("fallback_warnings") or []), "reasons:", cell.get("guard_reasons"), flush=True)
