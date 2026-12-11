#!/usr/bin/env python3
"""Where does the time go in a diffusion transformer (DiT) pipeline on one MI300X?

For one Diffusers pipeline (video: Wan2.1-T2V-1.3B; image: Qwen-Image), with a fixed prompt and seed:
  1. baseline (native SDPA, eager): total time, median denoise-step time, and a synchronized stage breakdown
     (text encoder / transformer / VAE decode / rest) from wrappers around those components;
  2. attention-backend sweep through diffusers' dispatcher (`transformer.set_attention_backend`), incl. AMD's
     `aiter_fa2_hub` (CK flash-attention from the Hub): median step time + PSNR of the output vs the baseline,
     so a backend that is fast but changes the picture is visible;
  3. torch.profiler over a short eager run: top GPU kernels and the GEMM / attention / other split;
  4. torch.compile of the transformer (first-call time = compile cost, then steady step time + PSNR).
Every step runs in try/except: a backend or compile that fails on gfx942 is recorded with its error (that is a
finding too), the rest continues. Outputs: <out>.json, sample frames as PNG.

usage: python3 dit_bench.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --kind video --steps 20 --out res.json
       python3 dit_bench.py --selftest      (no torch / diffusers needed; checks the helpers + the summary)
"""
import argparse, json, math, os, statistics, sys, time, traceback

PROMPT = ("A red fox walking through fresh snow in a quiet birch forest at sunrise, soft light, "
          "detailed fur, cinematic, slow camera pan")
NEG = "blurry, low quality, distorted, watermark, text"
BACKENDS = ["native", "_native_flash", "_native_efficient", "_native_math", "flash", "aiter_fa2_hub", "flex"]


def psnr(a, b):
    import numpy as np
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return None
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else round(10 * math.log10(1.0 / mse), 2)


def category(name):
    n = name.lower()
    if any(k in n for k in ("attn", "attention", "flash", "fmha", "sdpa", "mha_")):
        return "attention"
    if any(k in n for k in ("gemm", "cijk", "matmul", "hipblaslt", "rocblas", "_mm_", "addmm", "bmm", "linear", "conv")):
        return "gemm/conv"
    return "other"


def med(xs):
    return round(statistics.median(xs) * 1000, 1) if xs else None


def run_pipe(pipe, a, steps, seed=0, timings=None):
    """One generation. Returns (output array, total_s, per-step seconds list)."""
    import torch
    marks = []

    def cb(p, i, t, kw):
        torch.cuda.synchronize(); marks.append(time.perf_counter()); return kw

    g = torch.Generator(device="cuda").manual_seed(seed)
    kw = dict(prompt=PROMPT, negative_prompt=NEG, num_inference_steps=steps, generator=g, output_type="np",
              callback_on_step_end=cb)
    if a.kind == "video":
        kw.update(height=a.height, width=a.width, num_frames=a.frames, guidance_scale=5.0)
    else:
        kw.update(height=a.height, width=a.width, true_cfg_scale=4.0)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = pipe(**kw)
    torch.cuda.synchronize(); total = time.perf_counter() - t0
    arr = out.frames[0] if a.kind == "video" else out.images[0]
    steps_s = [marks[i] - marks[i - 1] for i in range(1, len(marks))]
    return arr, total, steps_s


def save_png(arr, path):
    try:
        import numpy as np
        from PIL import Image
        x = np.asarray(arr)
        if x.ndim == 4:                       # video: frames x H x W x C -> first, middle, last frame
            for j in sorted({0, len(x) // 2, len(x) - 1}):
                Image.fromarray((x[j].clip(0, 1) * 255).astype("uint8")).save(path.replace(".png", f"_f{j}.png"))
        else:
            Image.fromarray((x.clip(0, 1) * 255).astype("uint8")).save(path)
    except Exception as e:
        print("save_png failed:", e)


def wrap_timers(pipe, T):
    """Synchronized wall time per component; returns an undo function."""
    import torch
    undo = []

    def wrap(obj, attr, key):
        if obj is None or not hasattr(obj, attr):
            return
        fn = getattr(obj, attr)

        def w(*x, **k):
            torch.cuda.synchronize(); t = time.perf_counter()
            r = fn(*x, **k)
            torch.cuda.synchronize(); T[key] = T.get(key, 0.0) + time.perf_counter() - t
            return r
        setattr(obj, attr, w)
        undo.append(lambda o=obj, at=attr: o.__dict__.pop(at, None))

    wrap(getattr(pipe, "text_encoder", None), "forward", "text_encoder")
    wrap(getattr(pipe, "transformer", None), "forward", "transformer")
    wrap(getattr(pipe, "vae", None), "decode", "vae_decode")
    return lambda: [u() for u in undo]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--kind", choices=["video", "image"], default="video")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--height", type=int, default=480); ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--no-compile", action="store_true"); ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--out", default="dit.json"); ap.add_argument("--imgdir", default=".")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    import torch, diffusers
    from diffusers import DiffusionPipeline
    R = {"model": a.model, "kind": a.kind, "steps": a.steps, "size": [a.height, a.width] + ([a.frames] if a.kind == "video" else []),
         "torch": torch.__version__, "diffusers": diffusers.__version__, "gpu": torch.cuda.get_device_name(0),
         "baseline": None, "backends": {}, "compile": None, "profile": None, "errors": []}

    def dump():
        json.dump(R, open(a.out, "w"), indent=1)

    t = time.perf_counter()
    if a.kind == "video":
        from diffusers import AutoencoderKLWan, WanPipeline
        vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)
    else:
        pipe = DiffusionPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    pipe.to("cuda"); pipe.set_progress_bar_config(disable=True)
    R["load_s"] = round(time.perf_counter() - t, 1)
    tag = a.model.split("/")[-1]
    print(f"[dit] {a.model} loaded in {R['load_s']} s; torch {R['torch']} diffusers {R['diffusers']} on {R['gpu']}", flush=True)

    # warm-up (kernels, allocator), then the measured baseline with the stage breakdown
    run_pipe(pipe, a, 2)
    torch.cuda.reset_peak_memory_stats()
    T = {}
    undo = wrap_timers(pipe, T)
    base, total, st = run_pipe(pipe, a, a.steps)
    undo()
    T = {k: round(v, 2) for k, v in T.items()}
    T["rest"] = round(total - sum(T.values()), 2)
    R["baseline"] = {"backend": "native (default)", "total_s": round(total, 2), "median_step_ms": med(st),
                     "stages_s": T, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    save_png(base, os.path.join(a.imgdir, f"16_{tag}_native.png"))
    print("[dit] baseline", json.dumps(R["baseline"]), flush=True); dump()

    for b in [x for x in a.backends.split(",") if x]:
        try:
            pipe.transformer.set_attention_backend(b)
            run_pipe(pipe, a, 2)                                   # warm-up for this backend
            out, total, st = run_pipe(pipe, a, a.steps)
            R["backends"][b] = {"ok": True, "total_s": round(total, 2), "median_step_ms": med(st), "psnr_vs_native": psnr(out, base)}
            save_png(out, os.path.join(a.imgdir, f"16_{tag}_{b}.png"))
        except Exception as e:
            R["backends"][b] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            try:
                pipe.transformer.reset_attention_backend()
            except Exception:
                pass
        print(f"[dit] backend {b}:", json.dumps(R["backends"][b]), flush=True); dump()

    if not a.no_profile:
        try:
            # eager, native SDPA (before torch.compile, which cannot be undone in place)
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                run_pipe(pipe, a, 3)
            rows = []
            from torch.autograd import DeviceType
            for ev in prof.key_averages():
                # device kernels only: on ROCm the aten op that launches a kernel also carries
                # self device time, so summing ops + kernels double-counts (fixed 2026-12-11)
                if getattr(ev, "device_type", None) != DeviceType.CUDA:
                    continue
                dt = getattr(ev, "self_device_time_total", None)
                if dt is None:
                    dt = getattr(ev, "self_cuda_time_total", 0)
                if dt and dt > 0:
                    rows.append((ev.key, dt / 1000.0, ev.count))
            rows.sort(key=lambda r: -r[1])
            tot = sum(r[1] for r in rows) or 1.0
            cat = {}
            for k, ms, _ in rows:
                cat[category(k)] = cat.get(category(k), 0.0) + ms
            R["profile"] = {"note": "3 steps, whole pipeline, eager, native SDPA, device kernels only",
                            "gpu_ms_total": round(tot, 1),
                            "share_pct": {k: round(100 * v / tot, 1) for k, v in sorted(cat.items(), key=lambda kv: -kv[1])},
                            "top": [{"kernel": k[:120], "ms": round(ms, 1), "pct": round(100 * ms / tot, 1), "calls": c}
                                    for k, ms, c in rows[:12]]}
        except Exception as e:
            R["profile"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        print("[dit] profile:", json.dumps(R["profile"])[:600], flush=True); dump()
    if not a.no_compile:
        try:
            pipe.transformer.compile()
            out, t_first, _ = run_pipe(pipe, a, 2)                 # first call = compile + 2 steps
            out, total, st = run_pipe(pipe, a, a.steps)
            R["compile"] = {"ok": True, "first_call_s": round(t_first, 1), "total_s": round(total, 2),
                            "median_step_ms": med(st), "psnr_vs_native": psnr(out, base)}
        except Exception as e:
            R["compile"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            traceback.print_exc()
        print("[dit] compile:", json.dumps(R["compile"]), flush=True); dump()

    print("[dit] DONE", a.model, flush=True)


def summarize(files):
    L = ["# 16: DiT inference on one MI300X (Diffusers), where the time goes\n"]
    for f in files:
        try:
            R = json.load(open(f))
        except Exception as e:
            L.append(f"- {f}: not readable ({e})\n"); continue
        b = R.get("baseline") or {}
        L.append(f"## {R['model']} ({R['kind']}, {'x'.join(map(str, R['size']))}, {R['steps']} steps, bf16)\n")
        L.append(f"torch {R.get('torch')} / diffusers {R.get('diffusers')} / {R.get('gpu')}; load {R.get('load_s')} s\n")
        if b:
            L.append(f"Baseline (native SDPA, eager): {b['total_s']} s total, {b['median_step_ms']} ms per denoise step "
                     f"(CFG included), peak {b['peak_mem_gb']} GB. Stages (s): "
                     + ", ".join(f"{k} {v}" for k, v in b["stages_s"].items()) + "\n")
        L.append("| attention backend | works on gfx942 | ms / step | total s | PSNR vs native (dB) |")
        L.append("|---|---|---|---|---|")
        for k, v in R.get("backends", {}).items():
            if v.get("ok"):
                p = v["psnr_vs_native"]
                L.append(f"| {k} | yes | {v['median_step_ms']} | {v['total_s']} | {'identical' if p == float('inf') else p} |")
            else:
                L.append(f"| {k} | no: {v['error'][:90]} | - | - | - |")
        c = R.get("compile")
        if c:
            L.append("\ntorch.compile(transformer): " + (
                f"first call {c['first_call_s']} s (compile), then {c['median_step_ms']} ms/step, {c['total_s']} s total, "
                f"PSNR {c['psnr_vs_native']} dB" if c.get("ok") else f"FAILED: {c['error'][:200]}"))
        p = R.get("profile")
        if p and p.get("top"):
            L.append(f"\nProfile ({p['note']}): GPU time share " + ", ".join(f"{k} {v}%" for k, v in p["share_pct"].items()))
            L.append("\n| kernel | ms | % | calls |\n|---|---|---|---|")
            for r in p["top"][:8]:
                L.append(f"| `{r['kernel'][:70]}` | {r['ms']} | {r['pct']} | {r['calls']} |")
        elif p:
            L.append(f"\nProfile failed: {p.get('error', '')[:200]}")
        L.append("")
    return "\n".join(L)


def selftest():
    import numpy as np
    a = np.zeros((4, 4, 3)); b = a.copy(); b[0, 0, 0] = 0.1
    assert psnr(a, a) == float("inf") and psnr(a, b) == 36.81, psnr(a, b)   # mse = 0.01/48
    assert category("Cijk_Alik_Bljk_BBS_BH_MT256x128") == "gemm/conv"
    assert category("aiter::mha_fwd_bf16") == "attention" and category("elementwise_kernel") == "other"
    assert med([0.1, 0.2, 0.3]) == 200.0
    fake = {"model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "kind": "video", "size": [480, 832, 33], "steps": 20,
            "torch": "2.14", "diffusers": "0.43.0", "gpu": "AMD Instinct MI300X", "load_s": 30.0,
            "baseline": {"total_s": 20.0, "median_step_ms": 800.0, "peak_mem_gb": 20.1,
                         "stages_s": {"text_encoder": 0.5, "transformer": 16.0, "vae_decode": 3.0, "rest": 0.5}},
            "backends": {"native": {"ok": True, "total_s": 20.0, "median_step_ms": 800.0, "psnr_vs_native": float("inf")},
                         "aiter_fa2_hub": {"ok": True, "total_s": 15.0, "median_step_ms": 560.0, "psnr_vs_native": 41.2},
                         "flash": {"ok": False, "error": "ImportError: flash_attn is not installed"}},
            "compile": {"ok": True, "first_call_s": 95.0, "total_s": 18.0, "median_step_ms": 700.0, "psnr_vs_native": 39.0},
            "profile": {"note": "3 steps", "gpu_ms_total": 3000, "share_pct": {"attention": 55.0, "gemm/conv": 35.0, "other": 10.0},
                        "top": [{"kernel": "aten::_flash_attention_forward", "ms": 1500, "pct": 50, "calls": 90}]}}
    p = "/tmp/_dit_selftest.json" if os.access("/tmp", os.W_OK) else "_dit_selftest.json"
    json.dump(fake, open(p, "w"))
    s = summarize([p]); os.remove(p)
    assert "aiter_fa2_hub | yes | 560.0" in s and "identical" in s and "flash | no:" in s, s
    print(s); print("SELFTEST OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":
        print(summarize(sys.argv[2:]))
    else:
        main()
