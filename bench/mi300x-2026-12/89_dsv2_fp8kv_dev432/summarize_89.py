"""89 summary: per cell accuracy over runs, fp8 - base paired per backend. usage: summarize_89.py <dir> | selftest
Gate (same as idea 70's ACC gate, fixed before the rerun): a real drop = mean diff < -3 pp AND the 95% CI excludes 0."""
import glob, json, os, random, sys

CELLS = ("base_triton", "fp8_triton", "base_aiter", "fp8_aiter")


def load(d, c):
    rs = []
    for f in sorted(glob.glob(os.path.join(d, f"89_{c}_r*.json"))):
        try:
            j = json.load(open(f))
            if j.get("correct"):
                rs.append(j)
        except Exception:
            pass
    return rs


def permq(rs):  # per-question mean over runs
    n = min(len(r["correct"]) for r in rs)
    return [sum(r["correct"][i] for r in rs) / len(rs) for i in range(n)]


def paired(a, b, iters=4000, seed=0):
    rng = random.Random(seed); n = min(len(a), len(b)); d = [b[i] - a[i] for i in range(n)]
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, ms[int(0.025 * iters)], ms[int(0.975 * iters)]


def report(d):
    L = ["# 89: DeepSeek-V2-Lite-Chat fp8 KV vs bf16 KV on MI300X, GSM8K full test (1,319), greedy", "",
         "| cell | backend (server log) | runs | acc per run | mean | errors |", "|---|---|---|---|---|---|"]
    R = {}
    for c in CELLS:
        rs = load(d, c)
        R[c] = rs
        be = ""
        try:
            be = open(os.path.join(d, f"89_{c}.backend")).read().strip().replace("\n", "; ")
        except Exception:
            pass
        if rs:
            accs = [r["acc"] for r in rs]
            L.append(f"| {c} | {be} | {len(rs)} | {', '.join(f'{a:.4f}' for a in accs)} | {sum(accs) / len(accs):.4f} | "
                     f"{sum(r.get('errors', 0) for r in rs)} |")
        else:
            L.append(f"| {c} | {be} | 0 | not run / did not serve | | |")
    L += ["", "| backend | fp8 - base (pp) | 95% CI (pp) | gate (< -3 pp and CI excludes 0) |", "|---|---|---|---|"]
    real = []
    for be in ("triton", "aiter"):
        a, b = R.get(f"base_{be}"), R.get(f"fp8_{be}")
        if a and b:
            m, lo, hi = paired(permq(a), permq(b))
            drop = m < -0.03 and hi < 0
            real.append((be, drop, m))
            L.append(f"| {be} | {m * 100:+.2f} | [{lo * 100:+.2f}, {hi * 100:+.2f}] | {'REAL DROP' if drop else 'no'} |")
    if not real:
        v = "VERDICT no paired data"
    elif any(x[1] for x in real):
        v = "VERDICT fp8 KV drop CONFIRMED on " + ", ".join(f"{b} ({m * 100:+.1f} pp)" for b, dr, m in real if dr)
    else:
        v = "VERDICT drop NOT confirmed (" + ", ".join(f"{b} {m * 100:+.1f} pp" for b, dr, m in real) + "): the 12-19 -4.2 pp was a single-run result"
    L += ["", "Reference: idea 70 (12-19, nightly dev409, 500 questions, 1 run): base auto 0.726, fp8 auto 0.684, base ROCM_AITER_MLA 0.714.", "", v]
    return "\n".join(L)


def selftest():
    import tempfile
    d = tempfile.mkdtemp(); rng = random.Random(1)
    for c, p in (("base_triton", 0.73), ("fp8_triton", 0.68), ("base_aiter", 0.72), ("fp8_aiter", 0.715)):
        for r in (1, 2, 3):
            corr = [int(rng.random() < p) for _ in range(1319)]
            json.dump({"acc": sum(corr) / 1319, "correct": corr, "errors": 0}, open(os.path.join(d, f"89_{c}_r{r}.json"), "w"))
    s = report(d)
    assert "CONFIRMED on triton" in s and "aiter (" not in s.split("VERDICT")[1], s
    print("SELFTEST89 OK")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else print(report(sys.argv[1]))
