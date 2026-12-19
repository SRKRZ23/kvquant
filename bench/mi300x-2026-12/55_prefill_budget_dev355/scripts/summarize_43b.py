#!/usr/bin/env python3
"""Summarize idea 43 (arrival-rate sweep for Tim Urista): on-time completions per KV format against offered load.

Inputs in --out-dir:
  43_<arm>_g<gap>.json                      goodq.py output (summary + rows)
  43_<arm>_g<gap>_{before,after}.metrics.txt  Prometheus snapshots -> preemptions during that rate
  43_<arm>.server.log                       periodic stats lines -> peak KV usage / max waiting inside the rate window
  43_windows.tsv                            arm \t gap \t start 'MM-DD HH:MM:SS' \t end (container clock)
stdlib only. Prints a markdown table and one VERDICT line.
"""
import argparse, glob, json, os, re

# two vLLM formats: old "Running: N reqs, Waiting: N reqs ... KV cache usage: X%",
# 12-17 nightly (Rust frontend) "Reqs Running: N, Waiting: N, ... GPU KV cache used: X%"; ANSI colours stripped first
STAT = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d).*?Running: (\d+)(?: reqs)?, Waiting: (\d+)(?: reqs)?.*?KV cache (?:usage|used): ([\d.]+)%")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def metric(path, name):
    tot = 0.0
    try:
        for line in open(path):
            if line.startswith(name + "{") or line.startswith(name + " "):
                tot += float(line.rsplit(" ", 1)[1])
    except OSError:
        return None
    return tot


def windows(path):
    w = {}
    try:
        for line in open(path):
            p = line.rstrip("\n").split("\t")
            if len(p) == 4:
                w[(p[0], p[1])] = (p[2], p[3])
    except OSError:
        pass
    return w


def stats_in(log, t0, t1):
    peak_kv, max_wait, n = None, None, 0
    try:
        for line in open(log, errors="replace"):
            m = STAT.search(ANSI.sub("", line))
            if not m or not (t0 <= m.group(1) <= t1):   # same-year MM-DD HH:MM:SS strings sort chronologically
                continue
            n += 1
            kv, wt = float(m.group(4)), int(m.group(3))
            peak_kv = kv if peak_kv is None else max(peak_kv, kv)
            max_wait = wt if max_wait is None else max(max_wait, wt)
    except OSError:
        pass
    return peak_kv, max_wait, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="43b")
    a = ap.parse_args()
    P = a.prefix
    d = a.out_dir
    win = windows(os.path.join(d, f"{P}_windows.tsv"))
    rows = []
    for f in sorted(glob.glob(os.path.join(d, f"{P}_*_g*.json"))):
        m = re.match(P + r"_(.+)_g([\d.]+)\.json$", os.path.basename(f))
        if not m:
            continue
        arm, gap = m.group(1), m.group(2)
        s = json.load(open(f))["summary"]
        pb = metric(os.path.join(d, f"{P}_{arm}_g{gap}_before.metrics.txt"), "vllm:num_preemptions_total")
        pa = metric(os.path.join(d, f"{P}_{arm}_g{gap}_after.metrics.txt"), "vllm:num_preemptions_total")
        pre = (pa - pb) if (pa is not None and pb is not None) else None
        kv = wt = None; nst = 0
        if (arm, gap) in win:
            kv, wt, nst = stats_in(os.path.join(d, f"{P}_{arm}.server.log"), *win[(arm, gap)])
        rows.append(dict(arm=arm, gap=float(gap), ctx=s.get("ctx"), n=s["n"], correct=s["correct"], on_time=s["on_time"], good=s["good"],
                         missing=s["missing"], wall=s.get("wall_s"), pre=pre, kv=kv, wait=wt, nst=nst,
                         dl=s.get("deadline", {})))
    if not rows:
        print("no 43 results found"); print("VERDICT no results"); return
    rows.sort(key=lambda r: (r["arm"], -r["gap"]))
    dl = rows[0]["dl"]
    print(f"# {P} arrival-rate sweep, common random numbers (one seed, schedule scaled per rate) (ctx {rows[0].get('ctx')}, deadline TTFT <= {dl.get('ttft_s')} s, "
          f"TPOT <= {dl.get('tpot_ms')} ms)\n")
    print("| format | mean gap (s) | offered load (req/min) | correct | correct AND on time | missing | preemptions | "
          "peak KV usage | max waiting | stats lines |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = lambda v, fmt="{}": "n/a" if v is None else fmt.format(v)
        print(f"| {r['arm']} | {r['gap']:g} | {60 / r['gap']:.1f} | {r['correct']}/{r['n']} | {r['good']}/{r['n']} | "
              f"{r['missing']} | {f(r['pre'], '{:.0f}')} | {f(r['kv'], '{:.1f}%')} | {f(r['wait'])} | {r['nst']} |")
    # knee: per format, the highest offered load (smallest gap) at which every question is good
    knees = []
    for arm in sorted({r["arm"] for r in rows}):
        ok = [r["gap"] for r in rows if r["arm"] == arm and r["good"] == r["n"]]
        knees.append(f"{arm}: all on time down to a {min(ok):g} s gap" if ok else f"{arm}: never all on time")
    print("\nVERDICT " + "; ".join(knees))


if __name__ == "__main__":
    main()
