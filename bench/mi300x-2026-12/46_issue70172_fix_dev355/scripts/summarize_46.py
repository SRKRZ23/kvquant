"""46_summary.md from the 46_* files (stdlib only). Facts only; the verdict follows fixed rules.
usage: python3 summarize_46.py <results dir>      selftest: python3 summarize_46.py --selftest"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "24_quant_regress"))
from gsm24 import paired_ci  # noqa: E402

ARMS = [  # name, model label, what
    ("stock_skip0", "Qwen2.5-7B", "fp8 + skip 0, stock"),
    ("patched_skip0", "Qwen2.5-7B", "fp8 + skip 0, patched"),
    ("stock_fp8", "Qwen2.5-7B", "fp8, stock"),
    ("patched_fp8", "Qwen2.5-7B", "fp8, patched"),
    ("aiter_skip0", "Qwen2.5-7B", "fp8 + skip 0, ROCM_AITER_UNIFIED_ATTN (reference)"),
    ("q3_stock_skip0", "Qwen3-8B", "fp8 + skip 0, stock"),
    ("q3_patched_skip0", "Qwen3-8B", "fp8 + skip 0, patched"),
    ("q3_stock_fp8", "Qwen3-8B", "fp8, stock"),
]


def main(d):
    def js(p):
        try:
            return json.load(open(os.path.join(d, p)))
        except Exception:
            return None

    def text(p):
        try:
            return open(os.path.join(d, p)).read()
        except Exception:
            return ""

    def kv_tokens(arm):
        m = re.search(r"GPU KV cache size: ([\d,]+) tokens", text(f"46_{arm}.server.log"))
        return int(m.group(1).replace(",", "")) if m else None

    def backend(arm):
        m = re.search(r"attention \|\s+\d+ \| (\S+(?: \[kv_cache=\w+\])?)", text(f"46_{arm}.server.log"))
        return m.group(1) if m else "?"

    def layout(arm):
        m = re.search(r"Using (\w+) KV cache layout", text(f"46_{arm}.server.log"))
        return m.group(1) if m else "?"

    def tpots(arm):
        v = []
        for suf in ("", "_r2"):
            r = js(f"46_{arm}_c1_32k{suf}.json")
            if r and "mean_tpot_ms" in r:
                v.append(r["mean_tpot_ms"])
        return v

    def tpot(arm):
        v = tpots(arm)
        return sum(v) / len(v) if v else None

    def lmeval(arm):
        m = re.search(r"exact_match,strict-match\|[^|]*\|[^0-9]*([0-9.]+)", text(f"46_lmeval_{arm}.log")) or \
            re.search(r"\|strict-match\s*\|[^|]*\|exact_match\|[^|]*\|\s*([0-9.]+)", text(f"46_lmeval_{arm}.log"))
        return float(m.group(1)) if m else None

    out = []
    p = out.append
    ver = (text("46_versions.txt").strip().splitlines() or ["?"])[-1]
    p("# 46 ROCM_ATTN decode with --kv-cache-dtype-skip-layers: stock vs patched (candidate fix for vllm#70172)\n")
    p(f"vLLM / torch / Python, GPU: `{' '.join(text('46_versions.txt').split())}`. Patch: `46_rocm_fallback/46_fix.diff` (decode gate only).\n")

    p("## Probes (in-process, eager, 2 prompts x 64 tokens)\n")
    p("| probe | native decode calls | layouts seen (site, dtype, K stride[0:2], packed?, kernel-compatible?) | error |")
    p("|---|---|---|---|")
    probes = {}
    for name in ("stock_skip0", "patched_skip0", "stock_fp8"):
        r = js(f"46_probe_{name}.json"); probes[name] = r
        if not r:
            p(f"| {name} | - | missing | - |"); continue
        lay = "; ".join(f"{l['site']} {l['dtype'].replace('torch.', '')} {l['k_stride'][:2]} "
                        f"{'Y' if l['native_layout'] else 'N'}/{'-' if l['kernel_compatible'] is None else ('Y' if l['kernel_compatible'] else 'N')}"
                        for l in r["layouts"])
        p(f"| {name} | {r['native_decode_calls']} | {lay} | {r['error'] or '-'} |")
    a, b = probes.get("stock_skip0"), probes.get("patched_skip0")
    if a and b and a.get("texts") and b.get("texts"):
        same = sum(x == y for x, y in zip(a["texts"], b["texts"]))
        p(f"\nGreedy text, stock vs patched skip0: {same}/{len(a['texts'])} prompts identical (bitwise identity not expected: different kernels).")

    p("\n## Kernel tests\n")
    for tag in ("pr_stock", "pr_patched", "diag_stock", "diag_patched", "file_patched", "file_stock"):
        t = text(f"46_pytest_{tag}.log")
        if t:
            m = re.findall(r"^=*\s*(\d+ (?:passed|failed|error).*?)\s*=*$", t, re.M)
            p(f"- `{tag}`: {m[-1] if m else 'no summary line (see log)'}")
    for name in ("stock_skip0", "patched_skip0"):
        r = probes.get(name)
        if r and r.get("profile_top"):
            p(f"\nTop device kernels, probe {name} (3K context, 64 decode steps):\n")
            p("| kernel | device ms | calls |"); p("|---|---|---|")
            for k in r["profile_top"][:6]:
                p(f"| `{k['name'][:80]}` | {k['device_us'] / 1000:.1f} | {k['calls']} |")
    p("\n## Servers (32K context, prefix caching on)\n")
    base = js("46_gsm_stock_skip0.json")
    p("TPOT = mean of 2 runs x 3 requests (run means in brackets). GSM8K = chat harness, 1,319, greedy; lm_eval = gsm8k 5-shot strict-match.\n")
    p("| arm | model | config | backend | KV layout | fallback warnings | KV tokens | TPOT 32K x1 (ms) | out tok/s 2K x64 | GSM8K | vs stock skip0 (95% CI) | lm_eval |")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, model, what in ARMS:
        log = text(f"46_{name}.server.log")
        g = js(f"46_gsm_{name}.json")
        if not log and not g:
            continue
        if g and g.get("serve_failed"):
            p(f"| {name} | {model} | {what} | serve failed | | | | | | | | |"); continue
        warn = log.count("falling back to Triton")
        t = tpot(name); c64 = js(f"46_{name}_c64_2k.json")
        tps = f"{c64['output_throughput']:.0f}" if c64 and "output_throughput" in c64 else "-"
        acc, delta = "-", "-"
        if g and "acc" in g:
            acc = f"{g['acc']:.3f}"
            if name != "stock_skip0" and base and "correct" in base and "correct" in g:
                m, lo, hi = paired_ci(base["correct"], g["correct"]); delta = f"{m:+.3f} ({lo:+.3f}, {hi:+.3f})"
        kt = kv_tokens(name)
        runs = "/".join(f"{x:.2f}" for x in tpots(name))
        le = lmeval(name)
        p(f"| {name} | {model} | {what} | {backend(name)} | {layout(name)} | {warn} | {f'{kt:,}' if kt else '-'} | "
          f"{f'{t:.2f} [{runs}]' if t else '-'} | {tps} | {acc} | {delta} | {f'{le:.4f}' if le is not None else '-'} |")

    # verdict
    checks = []
    pr = probes.get("patched_skip0")
    checks.append(("patched probe: native decode kernel ran", bool(pr and pr["native_decode_calls"] > 0 and not pr["error"])))
    def counts(tag):
        t = text(f"46_pytest_{tag}.log")
        f = re.search(r"(\d+) failed", t); ps = re.search(r"(\d+) passed", t)
        return (int(ps.group(1)) if ps else 0, int(f.group(1)) if f else 0, bool(t))
    ps, fs, have = counts("pr_stock")
    checks.append(("new test FAILS on stock (shows the bug)", have and fs > 0))
    pp, fp, have = counts("pr_patched")
    checks.append(("new test PASSES patched", have and pp > 0 and fp == 0))
    fpp, ffp, have = counts("file_patched")
    if have:
        sp, sf, have_s = counts("file_stock")
        checks.append(("whole test file patched: no new failures", ffp == 0 or (have_s and sf >= ffp)))
    ts, tp, tf = tpot("stock_skip0"), tpot("patched_skip0"), tpot("stock_fp8")
    checks.append(("patched skip0 TPOT within 1.25x of plain fp8", bool(tp and tf and tp <= 1.25 * tf)))
    checks.append(("no fallback warning in patched skip0", "falling back to Triton" not in text("46_patched_skip0.server.log")
                   and bool(text("46_patched_skip0.server.log"))))
    g0, g1 = js("46_gsm_stock_skip0.json"), js("46_gsm_patched_skip0.json")
    if g0 and g1 and "correct" in g0 and "correct" in g1:
        m, lo, hi = paired_ci(g0["correct"], g1["correct"])
        checks.append(("GSM8K patched vs stock skip0: CI includes 0 and drop <= 0.02", lo <= 0 <= hi and m >= -0.02))
    else:
        checks.append(("GSM8K patched vs stock skip0 measured", False))
    pf, sf = tpot("patched_fp8"), tpot("stock_fp8")
    checks.append(("plain fp8 not slower patched (<= 1.05x)", bool(pf and sf and pf <= 1.05 * sf)))
    p("\n## Checks\n")
    for c, ok in checks:
        p(f"- [{'x' if ok else ' '}] {c}")
    if all(ok for _, ok in checks):
        v = f"FIX WORKS: skip0 decode {ts:.2f} -> {tp:.2f} ms/token at 32K (plain fp8 {tf:.2f}); accuracy and tests hold"
    elif not any(ok for _, ok in checks):
        v = "NO DATA / FIX FAILED: see checks"
    else:
        v = "PARTIAL: " + "; ".join(c for c, ok in checks if not ok) + " FAILED"
    p(f"\nVERDICT: {v}")
    return "\n".join(out)


def selftest():
    import tempfile
    d = tempfile.mkdtemp()
    w = lambda n, o: json.dump(o, open(os.path.join(d, n), "w"))  # noqa: E731
    open(os.path.join(d, "46_versions.txt"), "w").write("0.36.0rc1.dev300+gabc1234 2.14.0+rocm10.1.0\n")
    lay = {"site": "chunked_prefill_paged_decode", "dtype": "torch.float8_e4m3fnuz", "k_stride": [131072, 4096, 512, 16, 1],
           "native_layout": False, "kernel_compatible": True}
    w("46_probe_stock_skip0.json", {"native_decode_calls": 0, "layouts": [dict(lay, kernel_compatible=None)], "error": None, "texts": ["a", "b"]})
    w("46_probe_patched_skip0.json", {"native_decode_calls": 1792, "layouts": [lay], "error": None, "texts": ["a", "c"]})
    w("46_probe_stock_fp8.json", {"native_decode_calls": 1792, "layouts": [dict(lay, native_layout=True, kernel_compatible=None)], "error": None, "texts": []})
    open(os.path.join(d, "46_pytest_pr_stock.log"), "w").write("FAILED x\n========= 8 failed, 8 passed, 120 deselected in 40.1s =========\n")
    open(os.path.join(d, "46_pytest_pr_patched.log"), "w").write("========= 16 passed, 120 deselected in 39.0s =========\n")
    open(os.path.join(d, "46_lmeval_patched_skip0.log"), "w").write("|gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.8810|±  |0.0089|\n|     |       |strict-match    |     5|exact_match|↑  |0.8605|±  |0.0095|\n")
    for arm, t in (("stock_skip0", 63.4), ("patched_skip0", 4.8), ("stock_fp8", 4.74), ("patched_fp8", 4.75)):
        log = "INFO Using LBHNC KV cache layout.\nGPU KV cache size: 6,146,048 tokens\n"
        if arm == "stock_skip0":
            log += "WARNING Cannot use ROCm custom paged attention kernel, falling back to Triton implementation.\n"
        open(os.path.join(d, f"46_{arm}.server.log"), "w").write(log)
        w(f"46_{arm}_c1_32k.json", {"mean_tpot_ms": t})
        w(f"46_{arm}_c1_32k_r2.json", {"mean_tpot_ms": t})
    w("46_stock_skip0_c64_2k.json", {"output_throughput": 1515.0})
    w("46_gsm_stock_skip0.json", {"acc": 0.912, "correct": [1] * 912 + [0] * 88})
    w("46_gsm_patched_skip0.json", {"acc": 0.911, "correct": [1] * 911 + [0] * 89})
    s = main(d)
    assert "VERDICT: FIX WORKS: skip0 decode 63.40 -> 4.80" in s, s
    assert "| stock_skip0 | Qwen2.5-7B | fp8 + skip 0, stock | ? | LBHNC | 1 | 6,146,048 | 63.40 [63.40/63.40] | 1515 | 0.912 | - | - |" in s, s
    assert "8 failed, 8 passed" in s and "| 0.8605 |" in s, s
    # broken accuracy must flip the verdict
    w("46_gsm_patched_skip0.json", {"acc": 0.5, "correct": [1] * 500 + [0] * 500})
    assert "PARTIAL" in main(d) and "GSM8K" in main(d).split("VERDICT")[1]
    print("SELFTEST SUMMARIZE_46 OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        print(main(sys.argv[1]))
