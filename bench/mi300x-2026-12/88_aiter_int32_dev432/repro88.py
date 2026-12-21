#!/usr/bin/env python3
"""Idea 88: standalone repros of the three AITER process-killing cases idea 79 found on MI300X (2026-12-20), each in its
own child process, with a size sweep around the 2^31-element line to tell an int32 index overflow from a harness bug.

  A. rope_cached_thd_positions_offsets_2c_fwd_inplace (Triton, in place, called exactly as vllm/_aiter_ops.py does):
     79 saw HSA_STATUS_ERROR_MEMORY_FAULT for q[1100000,16,128] bf16 (2.25e9 elements, 4.2 GiB).
  B. gemm_a8w8_blockscale (fp8 x fp8 -> bf16, 1x128 activation scales, 128x128 weight scales): memory fault for
     A[150000,16384] fp8 (2.46e9 bytes = elements, 2.29 GiB). The bpreshuffle variant is run on the same shapes.
  C. topk_softmax_asm E=8 k=2 M=1: process abort (SIGABRT, rc -6) "cannot get heuristic kernel" instead of a Python
     exception. Mapped over M / E / dtype / renorm.
Every child prints one JSON line 'R88 {...}'. A child that dies is recorded with its exit code and stderr tail.
Inputs are contiguous and built here from random data (no prop79 import), so the snippet can go into an issue as is.

usage:
  repro88.py drive <out.json> [--budget-s S]   parent: runs every case in a child (timeout per child)
  repro88.py one <case-json>                   child: one case
  repro88.py fake-selftest                     Mac: drive with VZ88_FAKE=1 (torch-only stand-ins, simulated crashes)
"""
import json
import os
import subprocess
import sys
import time

FAKE = os.environ.get("VZ88_FAKE") == "1"
I31 = 2 ** 31


# ----------------------------------------------------------------------------------------------- cases
def cases():
    out = []
    # A. rope: q elements = T * 16 * 128 = T * 2048; 2^31 / 2048 = 1,048,576 tokens
    for T in (1_048_575, 1_048_577, 1_100_000):
        out.append(dict(kind="rope", T=T, Hq=16, Hk=2, D=128))
    out.append(dict(kind="rope", T=270_000, Hq=64, Hk=8, D=128))     # 2.21e9 elements with a real 64-head shape
    # B. block-scale GEMM: A elements = M * K; 2^31 / 16384 = 131,072 rows
    for op in ("gemm_a8w8_blockscale", "gemm_a8w8_blockscale_bpreshuffle"):
        for M in (131_071, 131_073, 150_000):
            out.append(dict(kind="gemm", op=op, M=M, N=256, K=16384))
    out.append(dict(kind="gemm", op="gemm_a8w8_blockscale", M=270_000, N=256, K=8192))   # same 2.2e9 with K=8192
    # C. topk_softmax_asm: which configs abort instead of raising
    for M in (1, 2, 4, 5, 8, 64):
        out.append(dict(kind="topk", E=8, k=2, M=M, dt="float32", renorm=True))
    out.append(dict(kind="topk", E=8, k=2, M=1, dt="float32", renorm=False))
    out.append(dict(kind="topk", E=8, k=2, M=1, dt="bfloat16", renorm=True))
    for E, k in ((16, 2), (64, 6), (128, 8), (256, 8)):
        out.append(dict(kind="topk", E=E, k=k, M=1, dt="float32", renorm=True))
    for c in out:
        c["id"] = "_".join(f"{k}{v}" for k, v in c.items() if k != "kind").replace(" ", "")
        c["id"] = c["kind"] + "_" + c["id"]
    return out


# ----------------------------------------------------------------------------------------------- child side
def relerr(o, r):
    import torch
    o, r = o.double(), r.double()
    if not bool(torch.isfinite(o).all()):
        return float("inf")
    return float((o - r).abs().max() / r.abs().max().clamp_min(1e-30))


def ops():
    if FAKE:
        return fake_ops()
    import importlib
    A = {}
    for name, mods, attr in (("rope", ["aiter.ops.triton.rope.rope", "aiter.ops.triton.rope"],
                              "rope_cached_thd_positions_offsets_2c_fwd_inplace"),
                             ("gemm_a8w8_blockscale", ["aiter"], "gemm_a8w8_blockscale"),
                             ("gemm_a8w8_blockscale_bpreshuffle", ["aiter"], "gemm_a8w8_blockscale_bpreshuffle"),
                             ("shuffle_weight", ["aiter.ops.shuffle"], "shuffle_weight"),
                             ("topk_softmax_asm", ["aiter"], "topk_softmax_asm"),
                             ("dtypes", ["aiter"], "dtypes")):
        for m in mods:
            try:
                A[name] = getattr(importlib.import_module(m), attr)
                break
            except Exception:
                pass
    return A


def fake_ops():
    """torch stand-ins with the same call signatures; abort above 2^31 elements / for topk E=8 M=1 (orchestration test)."""
    import torch

    def rope(q, k, cos, sin, pos, offs, style, reuse, nope_first):
        if q.numel() > I31:
            os.abort()
        c, s = cos[pos][:, None, :].to(q.dtype), sin[pos][:, None, :].to(q.dtype)
        for x in (q, k):
            h = x.shape[-1] // 2
            x1, x2 = x[..., :h].clone(), x[..., h:].clone()
            x[..., :h] = x1 * c - x2 * s
            x[..., h:] = x2 * c + x1 * s

    def gemm(xq, wq, xs, ws, dt):
        if xq.numel() > I31:
            os.abort()
        M, K = xq.shape
        a = (xq.float().view(M, K // 128, 128) * xs.reshape(M, K // 128, 1)).view(M, K)
        N = wq.shape[0]
        w = (wq.float().reshape(N // 128, 128, K // 128, 128) * ws.reshape(N // 128, 1, K // 128, 1)).reshape(N, K)
        return (a @ w.T).to(dt)

    def topk(w, ids, tok, g, renorm):
        if g.shape[1] == 8 and g.shape[0] == 1:
            sys.stderr.write("[AITER] fake: cannot get heuristic kernel! num_experts:8 topk:2\n"); sys.stderr.flush()
            os.abort()
        p = g.float().softmax(-1)
        tw, ti = p.topk(w.shape[1], -1)
        if renorm:
            tw = tw / tw.sum(-1, keepdim=True)
        w.copy_(tw); ids.copy_(ti.int())

    return dict(rope=rope, gemm_a8w8_blockscale=gemm, gemm_a8w8_blockscale_bpreshuffle=gemm,
                shuffle_weight=lambda w, layout=None: w, topk_softmax_asm=topk)


def one(c):
    import torch
    dev = "cpu" if FAKE else "cuda"
    A = ops()
    r = dict(id=c["id"], kind=c["kind"])
    t0 = time.time()
    g = torch.Generator(device=dev).manual_seed(88)
    if c["kind"] == "rope":
        T, Hq, Hk, D = c["T"], c["Hq"], c["Hk"], c["D"]
        if FAKE:
            T = T // 4096                                  # same code path at toy size; crash threshold scaled below
        MAXPOS = 32768
        inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device=dev).float() / D))
        fr = torch.outer(torch.arange(MAXPOS, device=dev).float(), inv)
        cos, sin = fr.cos().to(torch.bfloat16), fr.sin().to(torch.bfloat16)
        q = torch.empty(T, Hq, D, device=dev, dtype=torch.bfloat16)
        k = torch.empty(T, Hk, D, device=dev, dtype=torch.bfloat16)
        step = 65536
        for s in range(0, T, step):
            e = min(T, s + step)
            q[s:e] = torch.randn(e - s, Hq, D, generator=g, device=dev).to(torch.bfloat16)
            k[s:e] = torch.randn(e - s, Hk, D, generator=g, device=dev).to(torch.bfloat16)
        pos = torch.randint(0, MAXPOS, (T,), generator=g, device=dev)
        r.update(q_elements=q.numel() * (4096 if FAKE else 1), q_gib=round(q.numel() * 2 / 2**30, 3),
                 above_2p31=q.numel() * (4096 if FAKE else 1) > I31, contiguous=bool(q.is_contiguous() and k.is_contiguous()))
        head = (q[:256].clone(), k[:256].clone(), pos[:256].clone())
        tail = (q[-256:].clone(), k[-256:].clone(), pos[-256:].clone())
        if FAKE and c["T"] * Hq * D > I31:
            os.abort()
        A["rope"](q, k, cos, sin, pos, None, 0, True, False)      # NeoX, as vllm/_aiter_ops.py
        if not FAKE:
            torch.cuda.synchronize()

        def ref(qq, kk, pp):
            cc, ss = cos.float()[pp][:, None, :], sin.float()[pp][:, None, :]

            def rot(x):
                x = x.float(); h = x.shape[-1] // 2
                return torch.cat([x[..., :h] * cc - x[..., h:] * ss, x[..., h:] * cc + x[..., :h] * ss], -1)
            return torch.cat([rot(qq).flatten(1), rot(kk).flatten(1)], -1)
        r["head_err"] = relerr(torch.cat([q[:256].flatten(1), k[:256].flatten(1)], -1), ref(*head))
        r["tail_err"] = relerr(torch.cat([q[-256:].flatten(1), k[-256:].flatten(1)], -1), ref(*tail))
        r["ok"] = r["head_err"] <= 1e-2 and r["tail_err"] <= 1e-2
    elif c["kind"] == "gemm":
        if c["op"] not in A:
            r.update(ok=None, skipped=f"{c['op']} not importable"); return r
        M, N, K = c["M"], c["N"], c["K"]
        if FAKE:
            M = M // 4096
        fp8 = A["dtypes"].fp8 if "dtypes" in A else torch.float8_e4m3fnuz
        if FAKE:
            fp8 = torch.float8_e4m3fn
        xq = torch.empty(M, K, device=dev, dtype=fp8)
        step = 8192
        for s in range(0, M, step):
            e = min(M, s + step)
            xq[s:e] = (torch.randn(e - s, K, generator=g, device=dev) * 32).to(fp8)
        xs = torch.rand(M, K // 128, generator=g, device=dev) * 1e-2 + 1e-3
        wq = (torch.randn(N, K, generator=g, device=dev) * 32).to(fp8)
        ws = torch.rand(N // 128, K // 128, generator=g, device=dev) * 1e-2 + 1e-3
        el = M * K * (4096 if FAKE else 1)
        r.update(a_elements=el, a_gib=round(M * K / 2**30, 3), above_2p31=el > I31, contiguous=bool(xq.is_contiguous()))
        if FAKE and c["M"] * K > I31:
            os.abort()
        if c["op"].endswith("bpreshuffle"):
            out = A[c["op"]](xq, A["shuffle_weight"](wq, layout=(16, 16)), xs.t().contiguous().t(), ws, torch.bfloat16)
        else:
            out = A[c["op"]](xq, wq, xs, ws, torch.bfloat16)
        if not FAKE:
            torch.cuda.synchronize()
        w = (wq.float().reshape(N // 128, 128, K // 128, 128) * ws.reshape(N // 128, 1, K // 128, 1)).reshape(N, K)

        def ref(rows):
            a = (xq[rows].float().view(-1, K // 128, 128) * xs[rows].reshape(-1, K // 128, 1)).view(-1, K)
            return a @ w.T
        r["head_err"] = relerr(out[:128], ref(slice(0, 128)))
        r["tail_err"] = relerr(out[-128:], ref(slice(max(0, M - 128), M)))
        r["ok"] = r["head_err"] <= 1e-2 and r["tail_err"] <= 1e-2
    else:
        if "topk_softmax_asm" not in A:
            r.update(ok=None, skipped="topk_softmax_asm not importable"); return r
        M, E, k = c["M"], c["E"], c["k"]
        gating = torch.randn(M, E, generator=g, device=dev).to(getattr(torch, c["dt"]))
        w = torch.empty(M, k, device=dev, dtype=torch.float32)
        ids = torch.empty(M, k, device=dev, dtype=torch.int32)
        tok = torch.empty(M, k, device=dev, dtype=torch.int32)
        try:
            A["topk_softmax_asm"](w, ids, tok, gating, c["renorm"])
            if not FAKE:
                torch.cuda.synchronize()
        except Exception as e:     # the wanted behaviour for an unsupported config: a Python exception
            r.update(ok=None, raised=f"{type(e).__name__}: {str(e)[:300]}"); return r
        p = gating.float().softmax(-1)
        rw, _ = p.topk(k, -1)
        if c["renorm"]:
            rw = rw / rw.sum(-1, keepdim=True)
        r["err"] = relerr(w.sort(-1, descending=True).values, rw)
        r["ok"] = r["err"] <= 2e-4
    r["secs"] = round(time.time() - t0, 2)
    return r


# ----------------------------------------------------------------------------------------------- parent side
def classify(rc, err):
    if rc == 0:
        return "ran"
    if "MEMORY_FAULT" in err or "Memory access fault" in err:
        return "memory_fault"
    if "cannot get heuristic kernel" in err:
        return "abort_no_kernel"
    if rc == 124 or rc == "timeout":
        return "timeout"
    return f"died rc={rc}"


def drive(out, budget_s=900):
    T0 = time.time()
    res = dict(cases=[], fake=FAKE, started=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    try:
        import torch
        res["torch"] = torch.__version__
        if not FAKE:
            import aiter  # noqa: F401
            res["aiter"] = getattr(__import__("aiter"), "__version__", "?")
            res["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        res["env_error"] = str(e)[:300]
    for c in cases():
        if time.time() - T0 > budget_s:
            res["cases"].append(dict(c, outcome="skipped: budget")); continue
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", json.dumps(c)], capture_output=True,
                               text=True, timeout=300)
            rc, so, se = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            rc, so, se = "timeout", (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), ""
        line = [x for x in so.splitlines() if x.startswith("R88 ")]
        r = json.loads(line[-1][4:]) if line else {}
        row = dict(c, rc=rc, outcome=classify(rc, se), wall_s=round(time.time() - t0, 1), **r)
        el = c["T"] * c["Hq"] * c["D"] if c["kind"] == "rope" else c["M"] * c["K"] if c["kind"] == "gemm" else None
        if el is not None:      # from the case parameters, so a child that died before printing is still placed
            row.update(elements=el, above_2p31=el > I31)
        if rc != 0:
            row["stderr_tail"] = "\n".join(l for l in se.splitlines() if l.strip())[-700:]
        res["cases"].append(row)
        print("R88", row["id"], row["outcome"], {k: row.get(k) for k in ("ok", "head_err", "tail_err", "err", "raised")},
              f"{row['wall_s']}s", flush=True)
        json.dump(res, open(out, "w"), indent=1)
    res["elapsed_s"] = round(time.time() - T0, 1)
    json.dump(res, open(out, "w"), indent=1)
    print("R88 DONE", res["elapsed_s"], "s", flush=True)
    return 0


def summary(res):
    L = ["# 88: standalone repros of the AITER cases that killed the process in idea 79 (MI300X)", "",
         f"torch {res.get('torch')}, aiter {res.get('aiter')}, {res.get('gpu')}; {res.get('elapsed_s')} s", "",
         "| case | elements | > 2^31 | outcome | head err | tail err | note |", "|---|---|---|---|---|---|---|"]
    for r in res["cases"]:
        el = r.get("elements", "")
        note = r.get("raised") or r.get("skipped") or ""
        if r.get("err") is not None:
            note = f"err {r['err']:.2e}"
        if r.get("stderr_tail") and r["outcome"] != "ran":
            note = r["stderr_tail"].splitlines()[-1][:120] if not note else note
        he, te = r.get("head_err"), r.get("tail_err")
        L.append(f"| {r['id']} | {el} | {r.get('above_2p31', '')} | {r['outcome']} | "
                 f"{'' if he is None else f'{he:.2e}'} | {'' if te is None else f'{te:.2e}'} | {note} |")
    # threshold verdicts
    lines = []
    for kind, op in (("rope", None), ("gemm", "gemm_a8w8_blockscale"), ("gemm", "gemm_a8w8_blockscale_bpreshuffle")):
        rows = [r for r in res["cases"] if r["kind"] == kind and (op is None or r.get("op") == op) and "rc" in r]
        below = [r for r in rows if not r["above_2p31"]]
        above = [r for r in rows if r["above_2p31"]]
        bad = lambda r: r["outcome"] != "ran" or r.get("ok") is False
        if below and above:
            tag = ("INT32 LINE: all below 2^31 OK, all above fail" if not any(map(bad, below)) and all(map(bad, above))
                   else f"below 2^31: {sum(map(bad, below))}/{len(below)} bad, above: {sum(map(bad, above))}/{len(above)} bad")
            lines.append(f"- {op or 'rope_cached_thd_positions_offsets_2c_fwd_inplace'}: {tag}")
    tk = [r for r in res["cases"] if r["kind"] == "topk"]
    if tk:
        ab = [r["id"] for r in tk if r["outcome"] == "abort_no_kernel"]
        lines.append(f"- topk_softmax_asm: {len(ab)}/{len(tk)} configs abort the process (no heuristic kernel): {', '.join(ab) or 'none'}")
    L += ["", "## Findings", ""] + lines
    return "\n".join(L)


def fake_selftest():
    import tempfile
    os.environ["VZ88_FAKE"] = "1"
    out = os.path.join(tempfile.mkdtemp(), "88.json")
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "drive", out], capture_output=True, text=True,
                       env=dict(os.environ, VZ88_FAKE="1"), timeout=900)
    res = json.load(open(out))
    s = summary(res)
    by = {r["id"]: r for r in res["cases"]}
    errs = []
    for r in res["cases"]:
        if r["kind"] in ("rope", "gemm"):
            want = "died" if r["above_2p31"] else "ran"
            if (want == "ran") != (r["outcome"] == "ran"):
                errs.append(f"{r['id']}: {r['outcome']}")
            if r["outcome"] == "ran" and not r.get("ok"):
                errs.append(f"{r['id']}: ran but ok={r.get('ok')} {r.get('head_err')} {r.get('tail_err')}")
    if "INT32 LINE" not in s:
        errs.append("summary threshold line missing")
    print(s)
    print(p.stdout[-600:])
    print("SELFTEST88", "OK" if not errs else "FAIL " + "; ".join(errs), len(by), "cases")
    return 0 if not errs else 1


if __name__ == "__main__":
    op = sys.argv[1] if len(sys.argv) > 1 else ""
    if op == "one":
        print("R88 " + json.dumps(one(json.loads(sys.argv[2])), default=float), flush=True)
    elif op == "drive":
        b = float(sys.argv[sys.argv.index("--budget-s") + 1]) if "--budget-s" in sys.argv else 900
        sys.exit(drive(sys.argv[2], b))
    elif op == "summary":
        print(summary(json.load(open(sys.argv[2]))))
    elif op == "fake-selftest":
        sys.exit(fake_selftest())
    else:
        print(__doc__); sys.exit(2)
