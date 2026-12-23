#!/usr/bin/env python3
"""56 kernel search: stock vLLM ROCm Triton fallback (kernel_paged_attention_2d via chunked_prefill_paged_decode)
vs the split-KV variant (splitkv.py) over a config space, on the exact decode shapes of the census fallback groups.

Per shape (model signature x batch x context):
  1. stock = vLLM's own chunked_prefill_paged_decode (max_query_len 1), so the baseline is exactly what serving runs;
  2. correctness: stock vs an fp32 torch reference (first batch of each signature), every split config vs stock;
  3. timing: triton.testing.do_bench, median ms;
  4. search: segments {1..64} x tile {16,32,64} x (num_warps, num_stages) {(2,1),(4,1),(4,2),(8,1)}.
Then fits the serving rule (segments from seqs x kv_heads only, graph safe) and per-(head size, segments) launch
configs, and writes --rule (json read by splitkv.py via VZ56_RULE) and --out (all rows).

usage: search.py --out 56_search.json --rule 56_rule.json [--quick] [--groups a,b]
       search.py --smoke        (3 shapes, correctness only; the kill-test)
"""
import argparse, itertools, json, math, os, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splitkv  # noqa: E402

# group -> (HF id, physical block size, kv dtype, contexts). Block 400/800 = granite-4.0-h-tiny's hybrid page as
# logged in the census (block enlarged to the mamba page; bf16 / fp8 KV).
GROUPS = {
    "ministral.fp8": ("mistralai/Ministral-8B-Instruct-2410", 16, "fp8", [2048, 16384]),
    "ministral.base": ("mistralai/Ministral-8B-Instruct-2410", 16, "auto", [2048, 16384]),
    "qwen3.bs64": ("Qwen/Qwen3-8B", 64, "auto", [2048, 16384]),
    "qwen25.bs64": ("Qwen/Qwen2.5-7B-Instruct", 64, "auto", [2048, 16384]),
    "phi3mini.base": ("microsoft/Phi-3-mini-4k-instruct", 16, "auto", [1024, 3584]),
    "phi2.base": ("microsoft/phi-2", 16, "auto", [1024, 1920]),
    "olmo3.base": ("allenai/Olmo-3-7B-Instruct", 16, "auto", [2048, 16384]),
    "graniteh.base": ("ibm-granite/granite-4.0-h-tiny", 400, "auto", [2048, 16384]),
    "graniteh.fp8": ("ibm-granite/granite-4.0-h-tiny", 800, "fp8", [2048, 16384]),
}
# fallback facts if config.json cannot be read (from the census cells: hd, gqa)
FALLBACK = {"mistralai/Ministral-8B-Instruct-2410": (32, 8, 128, 32768), "Qwen/Qwen3-8B": (32, 8, 128, 0),
            "Qwen/Qwen2.5-7B-Instruct": (28, 4, 128, 0), "microsoft/Phi-3-mini-4k-instruct": (32, 32, 96, 2047),
            "microsoft/phi-2": (32, 32, 80, 0), "allenai/Olmo-3-7B-Instruct": (32, 32, 128, 4096),
            "ibm-granite/granite-4.0-h-tiny": (12, 4, 128, 0)}
BATCHES = [1, 4, 16, 32, 64]
SEGS = [1, 2, 4, 8, 16, 32, 64]
TILES = [16, 32, 64]
WS = [(2, 1), (4, 1), (4, 2), (8, 1)]


def model_shape(hf):
    try:
        from huggingface_hub import hf_hub_download
        c = json.load(open(hf_hub_download(hf, "config.json")))
        tc = c.get("text_config", c)
        nq = tc["num_attention_heads"]; nkv = tc.get("num_key_value_heads") or nq
        hd = tc.get("head_dim") or tc["hidden_size"] // nq
        sw = tc.get("sliding_window") or 0
        if tc.get("use_sliding_window") is False:
            sw = 0
        return nq, nkv, hd, int(sw or 0)
    except Exception as e:
        print(f"[56] config.json for {hf} unreadable ({e}); using census facts", flush=True)
        return FALLBACK[hf]


def make_case(nq, nkv, hd, block, kvdt, batch, ctx, seed=0):
    from vllm.platforms import current_platform
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    fp8 = kvdt == "fp8"
    el = 1 if fp8 else 2
    x = 16 // el
    nblk_seq = math.ceil(ctx / block)
    nblocks = batch * nblk_seq + 8
    kc = torch.randn((nblocks, nkv, hd // x, block, x), generator=g, device=dev, dtype=torch.float32) * 0.5
    vc = torch.randn((nblocks, nkv, hd, block), generator=g, device=dev, dtype=torch.float32) * 0.5
    if fp8:
        f8 = current_platform.fp8_dtype()
        kc, vc = kc.to(f8), vc.to(f8)
        ks = torch.tensor([0.9], device=dev, dtype=torch.float32); vs = torch.tensor([1.1], device=dev, dtype=torch.float32)
    else:
        kc, vc = kc.to(dt), vc.to(dt)
        ks = torch.tensor([1.0], device=dev, dtype=torch.float32); vs = torch.tensor([1.0], device=dev, dtype=torch.float32)
    perm = torch.randperm(nblocks - 8, generator=g, device=dev).to(torch.int32)
    bt = perm[: batch * nblk_seq].view(batch, nblk_seq).contiguous()
    # mild length spread so tiles do not all end on a block edge
    sl = torch.tensor([max(1, ctx - (i * 37) % 97) for i in range(batch)], device=dev, dtype=torch.int32)
    q = torch.randn((batch, nq, hd), generator=g, device=dev, dtype=torch.float32).to(dt)
    qsl = torch.arange(batch + 1, device=dev, dtype=torch.int32)
    return dict(q=q, kc=kc, vc=vc, ks=ks, vs=vs, bt=bt, sl=sl, qsl=qsl, nq=nq, nkv=nkv, hd=hd, block=block,
                kvdt=("fp8" if fp8 else "auto"), batch=batch, ctx=ctx)


def run_stock(c, sw):
    from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode
    out = torch.empty_like(c["q"])
    key = torch.empty((c["batch"], c["nkv"], c["hd"]), device="cuda", dtype=c["q"].dtype)
    chunked_prefill_paged_decode(
        query=c["q"], key=key, value=key, output=out, kv_cache_dtype=c["kvdt"], key_cache=c["kc"],
        value_cache=c["vc"], block_table=c["bt"], query_start_loc=c["qsl"], seq_lens=c["sl"],
        max_seq_len=int(c["sl"].max()), max_query_len=1, k_scale=c["ks"], v_scale=c["vs"],
        sliding_window=sw, sm_scale=1.0 / math.sqrt(c["hd"]))
    return out


def run_split(c, sw, segs, tile, warps, stages):
    out = torch.empty_like(c["q"])
    qpk = c["nq"] // c["nkv"]
    import triton
    splitkv.splitkv_decode(
        output=out, query=c["q"], key_cache=c["kc"], value_cache=c["vc"], sinks=None, block_table=c["bt"],
        seq_lens=c["sl"], alibi_slopes=None, scale=1.0 / math.sqrt(c["hd"]), k_scale=c["ks"], v_scale=c["vs"],
        output_scale=None, num_query_heads=c["nq"], num_queries_per_kv=qpk,
        num_queries_per_kv_padded=max(triton.next_power_of_2(qpk), 16), tile=tile,
        physical_block_size=c["block"], head_size=c["hd"], sliding_window=sw, query_start_loc=c["qsl"],
        interleaved_v_pack_factor=0, num_segments=segs, num_warps=warps, num_stages=stages)
    return out


def reference(c, sw, b=0):
    """fp32 attention for sequence b from the 5D/4D cache layout."""
    hd, blk, nkv, nq = c["hd"], c["block"], c["nkv"], c["nq"]
    L = int(c["sl"][b]); nb = math.ceil(L / blk)
    ids = c["bt"][b, :nb].long()
    K = c["kc"][ids].float() * float(c["ks"][0])  # [nb, nkv, hd/x, blk, x]
    V = c["vc"][ids].float() * float(c["vs"][0])  # [nb, nkv, hd, blk]
    K = K.permute(1, 0, 3, 2, 4).reshape(nkv, nb * blk, hd)[:, :L]
    V = V.permute(1, 0, 3, 2).reshape(nkv, nb * blk, hd)[:, :L]
    q = c["q"][b].float().view(nkv, nq // nkv, hd)
    s = torch.einsum("hqd,htd->hqt", q, K) / math.sqrt(hd)
    if sw > 0:
        pos = torch.arange(L, device=s.device)
        s = s.masked_fill(((L - 1) - pos >= sw)[None, None, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.einsum("hqt,htd->hqd", p, V).reshape(nq, hd)


def bench(fn):
    import triton
    return float(triton.testing.do_bench(fn, warmup=10, rep=40, return_mode="median"))


def smoke():
    ok = True
    for grp, batch, ctx in (("ministral.fp8", 1, 4096), ("phi3mini.base", 4, 3584), ("graniteh.base", 2, 2048)):
        hf, blk, kvdt, _ = GROUPS[grp]
        nq, nkv, hd, sw = model_shape(hf)
        c = make_case(nq, nkv, hd, blk, kvdt, batch, ctx)
        st = run_stock(c, sw)
        ref = reference(c, sw)
        e_ref = (st[0].float() - ref).abs().max().item()
        e = max((run_split(c, sw, s, t, 4, 1).float() - st.float()).abs().max().item() for s, t in ((1, 16), (8, 32), (16, 16)))
        good = e_ref < 3e-2 and e < 3e-2 and torch.isfinite(st).all().item()
        ok &= good
        print(f"RESULT VZ56_SMOKE {grp} b={batch} ctx={ctx} stock_vs_ref={e_ref:.2e} split_vs_stock={e:.2e} {'OK' if good else 'BAD'}", flush=True)
    return ok


def fit(rows, cus):
    """Pick target_programs_per_cu minimizing the geometric-mean time of the chosen config vs stock, with a
    per-shape guard (no shape more than 3% slower than stock). Configs per (hd, segments) = lowest summed time."""
    cfg = {}
    by = {}
    for r in rows:
        if r["kind"] != "split" or not r["ok"]:
            continue
        by.setdefault((r["hd"], r["segs"]), {}).setdefault((r["tile"], r["warps"], r["stages"]), []).append(r)
    for (hd, s), d in by.items():
        # only configs measured on every shape of that (hd, s)
        n = max(len(v) for v in d.values())
        best = min((k for k, v in d.items() if len(v) == n), key=lambda k: sum(x["ms"] for x in d[k]))
        cfg[f"{hd}:{s}"] = {"tile": best[0], "num_warps": best[1], "num_stages": best[2]}
    shapes = {}
    for r in rows:
        shapes.setdefault(r["shape"], []).append(r)

    def time_for(rs, s):
        st = next(x for x in rs if x["kind"] == "stock")
        if s == 1:
            return st["ms"], st["ms"]
        c = cfg.get(f"{st['hd']}:{s}")
        m = [x["ms"] for x in rs if x["kind"] == "split" and x["ok"] and x["segs"] == s and c
             and (x["tile"], x["warps"], x["stages"]) == (c["tile"], c["num_warps"], c["num_stages"])]
        return (m[0] if m else float("inf")), st["ms"]

    best_k, best_score = None, float("inf")
    table = []
    for k in (0.5, 1, 1.5, 2, 3, 4, 6, 8):
        logs, worst = [], 0.0
        for sh, rs in shapes.items():
            st = next(x for x in rs if x["kind"] == "stock")
            want = k * cus / max(1, st["batch"] * st["nkv"])
            s = 1 if want <= 1.5 else max(1, min(64, 1 << int(round(math.log2(want)))))
            t, t0 = time_for(rs, s)
            logs.append(math.log(t / t0)); worst = max(worst, t / t0)
        score = math.exp(sum(logs) / len(logs))
        table.append({"k": k, "geomean_vs_stock": round(score, 4), "worst_vs_stock": round(worst, 3)})
        if worst <= 1.03 and score < best_score:
            best_k, best_score = k, score
    return {"target_programs_per_cu": best_k or 2.0, "max_segments": 64, "min_tiles_per_segment": 0,
            "cfg": cfg, "fit_table": table, "cus": cus, "fit_ok": best_k is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out"); ap.add_argument("--rule"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--groups", default=""); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.cuda.set_device(0)
    if a.smoke:
        sys.exit(0 if smoke() else 1)
    groups = [g for g in (a.groups.split(",") if a.groups else GROUPS) if g]
    batches = [1, 16, 64] if a.quick else BATCHES
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    rows, t0 = [], time.time()
    for grp in groups:
        hf, blk, kvdt, ctxs = GROUPS[grp]
        nq, nkv, hd, sw = model_shape(hf)
        print(f"[56] {grp}: nq={nq} nkv={nkv} hd={hd} sw={sw} block={blk} kv={kvdt} ({time.time()-t0:.0f}s)", flush=True)
        first = True
        for ctx, batch in itertools.product(ctxs, batches):
            c = make_case(nq, nkv, hd, blk, kvdt, batch, ctx)
            sh = f"{grp}|b{batch}|ctx{ctx}"
            base = dict(shape=sh, group=grp, batch=batch, ctx=ctx, nq=nq, nkv=nkv, hd=hd, sw=sw, block=blk, kv=kvdt)
            try:
                st = run_stock(c, sw)
                ms0 = bench(lambda: run_stock(c, sw))
            except Exception as e:
                print(f"[56] stock failed on {sh}: {e}", flush=True); continue
            row = dict(base, kind="stock", ms=ms0, ok=bool(torch.isfinite(st).all().item()))
            if first:
                row["err_vs_ref"] = (st[0].float() - reference(c, sw)).abs().max().item(); first = False
            rows.append(row)
            tiles_total = math.ceil(ctx / 16)
            best = (ms0, "stock")
            for s, t, (w, ns) in itertools.product(SEGS, TILES, WS):
                if s > 1 and s * 2 > math.ceil(ctx / t):
                    continue
                try:
                    o = run_split(c, sw, s, t, w, ns)
                    err = (o.float() - st.float()).abs().max().item()
                    ok = err < 3e-2 and bool(torch.isfinite(o).all().item())
                    ms = bench(lambda: run_split(c, sw, s, t, w, ns)) if ok else float("inf")
                except Exception as e:
                    err, ok, ms = None, False, float("inf")
                    print(f"[56] cfg s={s} t={t} w={w} st={ns} failed on {sh}: {str(e)[:160]}", flush=True)
                rows.append(dict(base, kind="split", segs=s, tile=t, warps=w, stages=ns, ms=ms, err=err, ok=ok))
                if ok and ms < best[0]:
                    best = (ms, f"s={s} t={t} w={w} st={ns}")
            print(f"RESULT VZ56_SHAPE {sh} stock={ms0:.4f}ms best={best[0]:.4f}ms ({best[1]}) x{ms0/best[0]:.2f}", flush=True)
            del c
            torch.cuda.empty_cache()
    rule = fit(rows, cus)
    json.dump({"rows": rows, "rule": rule, "device": torch.cuda.get_device_name(0), "cus": cus}, open(a.out, "w"))
    json.dump(rule, open(a.rule, "w"), indent=1)
    print(f"RESULT VZ56_RULE k={rule['target_programs_per_cu']} fit_ok={rule['fit_ok']} cfgs={len(rule['cfg'])} "
          f"table={json.dumps(rule['fit_table'])}", flush=True)


if __name__ == "__main__":
    main()
