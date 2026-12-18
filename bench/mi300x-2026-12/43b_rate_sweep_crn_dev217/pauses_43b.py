"""Per-miss breakdown of the 43b rate sweep (Tim Urista's follow-up question), from data already pulled.
For each arm x rate: misses, which deadline each miss broke, how many other 128K prompts arrived while the missed
request was decoding, and the aggregate count of long inter-token gaps from the server's ITL histogram
(before/after metrics diff). Per-request token timestamps were not saved, so gaps are per cell, not per request.
usage: python3 pauses_43b.py <results dir> [prefix=43b]"""
import json, re, sys, os

d = sys.argv[1]
P = sys.argv[2] if len(sys.argv) > 2 else "43b"
import glob


def buckets(path):
    out = {}
    for line in open(path):
        m = re.match(r'vllm:inter_token_latency_seconds_bucket\{le="([^"]+)"', line)
        if m:
            out[m.group(1)] = float(line.split()[-1])
        m = re.match(r'vllm:inter_token_latency_seconds_(sum|count)\{', line)
        if m:
            out[m.group(1)] = float(line.split()[-1])
    return out


print("| arm | req/min | good | misses (TTFT / TPOT) | other prefills overlapping a missed answer's decode | ITL gaps 0.5-1 s | 1-2.5 s | >2.5 s | gaps >=0.5 s per miss | TPOT of misses (ms) | rule 'next prompt before I finish alone' matches |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
cells = sorted({(m.group(1), int(m.group(2))) for f in glob.glob(os.path.join(d, f"{P}_*_g*.json"))
                for m in [re.match(P + r"_(.+)_g(\d+)\.json$", os.path.basename(f))] if m}, key=lambda c: (c[0], -c[1]))
# time a request takes alone = median e2e of on-time requests in the arm's lowest-load cell
ALONE = {}
for arm, g in cells:
    if arm in ALONE:
        continue
    gr = [r["e2e_s"] for r in json.load(open(os.path.join(d, f"{P}_{arm}_g{g}.json")))["rows"] if r["good"]]
    ALONE[arm] = sorted(gr)[len(gr) // 2] if gr else None
for arm, g in cells:
    rate = 60 // g
    if True:
        p = os.path.join(d, f"{P}_{arm}_g{g}.json")
        J = json.load(open(p)); rows = J["rows"]; S = J["summary"]
        dl_ttft, dl_tpot = S["deadline"]["ttft_s"], S["deadline"]["tpot_ms"]
        miss = [r for r in rows if not r["good"]]
        nt = sum(1 for r in miss if r["ttft_s"] is not None and r["ttft_s"] > dl_ttft)
        np_ = sum(1 for r in miss if r["tpot_ms"] is not None and r["tpot_ms"] > dl_tpot)
        overl = []
        for r in miss:
            t0 = r["arrival_s"] + (r["ttft_s"] or 0); t1 = r["arrival_s"] + (r["e2e_s"] or 0)
            # another request's prefill window [arrival, arrival + ttft] overlapping this request's decode window
            overl.append(sum(1 for o in rows if o is not r and o["ttft_s"] is not None
                             and o["arrival_s"] < t1 and o["arrival_s"] + o["ttft_s"] > t0))
        b0, b1 = buckets(os.path.join(d, f"{P}_{arm}_g{g}_before.metrics.txt")), buckets(os.path.join(d, f"{P}_{arm}_g{g}_after.metrics.txt"))
        diff = {k: b1.get(k, 0) - b0.get(k, 0) for k in b1}
        les = sorted((float(k), k) for k in diff if k not in ("sum", "count") and k != "+Inf")
        def cnt_le(x):
            ks = [k for v, k in les if abs(v - x) < 1e-9]
            return diff[ks[0]] if ks else None
        tot = diff.get("+Inf", diff.get("count"))
        c05, c1, c25 = cnt_le(0.5), cnt_le(1.0), cnt_le(2.5)
        g1 = (c1 - c05) if None not in (c1, c05) else None
        g2 = (c25 - c1) if None not in (c25, c1) else None
        g3 = (tot - c25) if None not in (tot, c25) else None
        big = (tot - c05) if None not in (tot, c05) else None
        srt = sorted(rows, key=lambda r: r["arrival_s"])
        alone = ALONE.get(arm)
        pred = [i + 1 < len(srt) and alone is not None and srt[i + 1]["arrival_s"] - r["arrival_s"] < alone for i, r in enumerate(srt)]
        rule = sum(pr == (not r["good"]) for pr, r in zip(pred, srt))
        per = f"{big / len(miss):.1f}" if miss and big is not None else "-"
        tp = ", ".join(f"{r['tpot_ms']:.0f}" for r in miss if r["tpot_ms"] is not None)
        print(f"| {arm} | {rate} | {S['good']}/{S['n']} | {len(miss)} ({nt} / {np_}) | {overl} | {g1:.0f} | {g2:.0f} | {g3:.0f} | {per} | {tp} | {rule}/{len(srt)} (alone {alone:.1f} s) |" if alone else f"| {arm} | {rate} | {S['good']}/{S['n']} | {len(miss)} | - | - | - | - | - | {tp} | - |")
if cells:
    print("\nITL histogram bucket edges available:", [k for _, k in les])
else:
    print("no cells found")
