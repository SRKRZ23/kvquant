#!/usr/bin/env python3
"""Kernel probe for one census cell: run the engine in-process (eager, so the profiler sees each kernel), profile
64 decode steps at ~2.5K context, and classify the attention kernels that took the time.
usage: probe_kernels.py '<cell json>' <out.json>"""
import json, os, sys, time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
C = json.loads(sys.argv[1]); OUT = sys.argv[2]
for k, v in C["env"].items():
    os.environ[k] = v

# name fragments -> class (from the 12-18 #75569 profiles + vLLM/AITER kernel names)
CLASSES = [("triton_fallback", ["kernel_paged_attention_2d", "context_attention_fwd", "_fwd_kernel"]),
           ("hip_native", ["_rocm_C::paged_attention", "paged_attention_ll4mi", "paged_attention_rocm", "_paged_attention_kernel"]),
           ("triton_unified", ["kernel_unified_attention", "unified_attention_2d", "unified_attention_3d"]),
           ("aiter", ["aiter", "fmha", "pa_fwd", "mha_fwd", "paged_attention_v1"]),
           ("mla", ["mla", "decode_attention"])]


def classify(name):
    n = name.lower()
    for cls, frags in CLASSES:
        if any(f.lower() in n for f in frags):
            return cls
    return None


def args_to_kwargs(args):
    kw, i = {}, 0
    while i < len(args):
        k = args[i].lstrip("-").replace("-", "_"); v = args[i + 1]; i += 2
        if k == "kv_cache_dtype_skip_layers":
            v = v.split(",")
        elif k == "block_size":
            v = int(v)
        elif k == "speculative_config":
            v = json.loads(v)
        kw[k] = v
    return kw


R = {"cell": C["id"], "error": None}
t0 = time.time()
try:
    import torch, vllm
    from vllm import LLM, SamplingParams
    from torch.profiler import ProfilerActivity, profile
    kw = dict(model=C["model"], enforce_eager=True, max_model_len=min(4096, C["max_len"]), gpu_memory_utilization=0.6)
    kw.update(args_to_kwargs(C["args"]))
    try:
        llm = LLM(**kw)
    except TypeError as e:
        if "attention_backend" in str(e) and "attention_backend" in kw:
            kw["attention_config"] = {"backend": kw.pop("attention_backend")}; llm = LLM(**kw)
        else:
            raise
    n_items = 300 if C["max_len"] >= 4096 else 120
    prompt = " ".join(f"item {i} is {i * 7 % 101}." for i in range(n_items)) + " Repeat the first ten items."
    llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True))
    rows = []
    for ev in prof.key_averages():
        dev = getattr(ev, "self_device_time_total", None) or getattr(ev, "self_cuda_time_total", 0)
        if dev:
            rows.append({"name": ev.key[:140], "device_us": round(dev, 1), "calls": ev.count, "class": classify(ev.key)})
    rows.sort(key=lambda r: -r["device_us"])
    attn = [r for r in rows if r["class"]]
    tot = {}
    for r in attn:
        tot[r["class"]] = tot.get(r["class"], 0) + r["device_us"]
    R.update(vllm=vllm.__version__, top=rows[:15], attn_kernels=[r["name"] for r in attn[:5]], attn_us_by_class=tot,
             attn_class=max(tot, key=tot.get) if tot else None)
except Exception as e:
    R["error"] = f"{type(e).__name__}: {e}"[:600]
R["wall_s"] = round(time.time() - t0, 1)
json.dump(R, open(OUT, "w"), indent=1)
print("RESULT VZ49_PROBE", json.dumps({k: R.get(k) for k in ("cell", "attn_class", "attn_us_by_class", "error")}), flush=True)
