#!/usr/bin/env python3
"""parse_sgl.py <dir> <cell id> <model> <serve_failed 0|1> -> 50_<id>.cell.json"""
import json, os, re, sys

R, cid, model, failed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def j(n):
    try:
        return json.load(open(os.path.join(R, n)))
    except Exception:
        return None


try:
    L = ANSI.sub("", open(os.path.join(R, f"50_{cid}.server.log"), errors="ignore").read())
except Exception:
    L = ""
picked = re.findall(r"attention_backend='?([\w-]+)'?", L)
warn = sorted({l.strip()[-260:] for l in L.splitlines() if re.search(r"(?i)fall(ing)? ?back|not supported|unsupported|disabl|slow path", l)})[:20]
errs = [l.strip()[:300] for l in L.splitlines() if re.search(r"(Error|Exception|Traceback)", l)][-5:]
t = j(f"50_{cid}_c1.json"); g = j(f"50_{cid}_gsm.json")
c = {"id": cid, "engine": "sglang", "model": model, "group": cid.rsplit(".", 1)[0], "backend": cid.rsplit(".", 1)[1],
     "serve_failed": failed, "picked": sorted(set(picked))[:3] or None, "warnings": warn, "errors": errs,
     "tpot_ms": t and t.get("mean_tpot_ms"), "client": (t or {}).get("client", "vllm-bench"), "ttft_ms": t and t.get("mean_ttft_ms"),
     "gsm_acc": g and (None if g.get("errors", 0) >= g.get("n", 1) * 0.5 else g.get("acc")), "gsm_correct": g and g.get("correct")}
json.dump(c, open(os.path.join(R, f"50_{cid}.cell.json"), "w"), indent=1)
print("RESULT VZ50_CELL", json.dumps({k: c[k] for k in ("id", "serve_failed", "picked", "tpot_ms", "gsm_acc")}), "warnings:", len(warn))
