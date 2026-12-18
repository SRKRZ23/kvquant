"""Idea 46 probe: what KV cache layout does each layer get, and which decode path runs?

Runs the engine IN-PROCESS (VLLM_ENABLE_V1_MULTIPROCESSING=0, enforce_eager) so the wrappers below see every call.
Records, per distinct cache layout: shapes, strides, dtype, has_native_kv_cache_layout(), the fix's predicate (if
the patch is applied), which function asked (write path vs decode path), and counts native-kernel decode calls.
Also saves the greedy outputs of 2 short prompts so stock vs patched text can be compared.

usage: python3 probe_layout.py <model> <arm name> <out.json> [--kv fp8] [--skip 0] [--backend ROCM_ATTN]
"""
import argparse
import json
import os
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("arm"); ap.add_argument("out")
ap.add_argument("--kv", default="auto"); ap.add_argument("--skip", default="")
ap.add_argument("--backend", default="")
a = ap.parse_args()

import torch  # noqa: E402
import vllm  # noqa: E402
import vllm.v1.attention.ops.chunked_prefill_paged_decode as cp  # noqa: E402

try:
    import vllm.v1.attention.backends.rocm_attn as ra
except Exception:  # pragma: no cover
    ra = None

layouts = {}
calls = {"native_decode": 0, "gate_calls": 0}
orig_native = cp.has_native_kv_cache_layout
compat = getattr(cp, "has_kernel_compatible_kv_cache_layout", None)


def record(k, v, site):
    key = (site, str(k.dtype), tuple(k.shape[1:]), tuple(k.stride()), tuple(v.stride()))
    if key in layouts:
        layouts[key]["n"] += 1
        return
    layouts[key] = {
        "site": site, "dtype": str(k.dtype), "k_shape": list(k.shape), "k_stride": list(k.stride()),
        "v_shape": list(v.shape), "v_stride": list(v.stride()),
        "k_packed_block": k.shape[1:].numel(), "v_packed_block": v.shape[1:].numel(),
        "native_layout": bool(orig_native(k, v)),
        "kernel_compatible": (bool(compat(k, v)) if compat else None),
        "k_block_contig": bool(k[0, 0].is_contiguous()), "v_block_contig": bool(v[0, 0].is_contiguous()),
        "n": 1,
    }


def wrapped_native(k, v):
    record(k, v, sys._getframe(1).f_code.co_name)
    return orig_native(k, v)


cp.has_native_kv_cache_layout = wrapped_native
if ra is not None and hasattr(ra, "has_native_kv_cache_layout"):
    ra.has_native_kv_cache_layout = wrapped_native
if compat is not None:
    def wrapped_compat(k, v):
        calls["gate_calls"] += 1
        record(k, v, "decode_gate(patched)")
        return compat(k, v)
    cp.has_kernel_compatible_kv_cache_layout = wrapped_compat

real_op = cp.ops.paged_attention_rocm


def counting_op(*args, **kw):
    calls["native_decode"] += 1
    return real_op(*args, **kw)


cp.ops.paged_attention_rocm = counting_op

from vllm import LLM, SamplingParams  # noqa: E402

kw = dict(model=a.model, kv_cache_dtype=a.kv, enforce_eager=True, max_model_len=4096,
          gpu_memory_utilization=0.5, enable_prefix_caching=False)
if a.skip:
    kw["kv_cache_dtype_skip_layers"] = a.skip.split(",")
if a.backend:
    kw["attention_backend"] = a.backend
t0 = time.time()
err = None
texts = []
prof_top = []
try:
    try:
        llm = LLM(**kw)
    except TypeError as e:  # older/newer arg name: fall back to the attention_config dict
        if "attention_backend" in str(e) and a.backend:
            kw.pop("attention_backend"); kw["attention_config"] = {"backend": a.backend}
            llm = LLM(**kw)
        else:
            raise
    prompts = ["Explain in two sentences why the sky is blue.",
               "Write the numbers from 1 to 30 separated by commas."]
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    outs = llm.generate(prompts, sp)
    texts = [o.outputs[0].text for o in outs]
    # profile one request with a ~2.5K-token context, 64 decode steps: which attention kernels take the time
    long_prompt = " ".join(f"item {i} is {i * 7 % 101}." for i in range(300)) + " Repeat the first ten items."   # ~2.5K tokens (500 items = 4097 > max_model_len 4096 on 12-18)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        llm.generate([long_prompt], SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True))
    rows = []
    for ev in prof.key_averages():
        dev = getattr(ev, "self_device_time_total", None)
        if dev is None:
            dev = getattr(ev, "self_cuda_time_total", 0)
        if dev:
            rows.append({"name": ev.key[:120], "device_us": round(dev, 1), "calls": ev.count})
    prof_top = sorted(rows, key=lambda r: -r["device_us"])[:12]
except Exception as e:  # record, do not crash the bundle
    err = f"{type(e).__name__}: {e}"

R = {"arm": a.arm, "model": a.model, "kv": a.kv, "skip": a.skip, "backend": a.backend or "default",
     "vllm": vllm.__version__, "torch": torch.__version__, "patched": compat is not None,
     "native_decode_calls": calls["native_decode"], "patched_gate_calls": calls["gate_calls"],
     "layouts": list(layouts.values()), "texts": texts, "profile_top": prof_top, "error": err, "wall_s": round(time.time() - t0, 1)}
json.dump(R, open(a.out, "w"), indent=1)
print("RESULT VZ46_PROBE", json.dumps({k: R[k] for k in ("arm", "patched", "native_decode_calls", "error")}),
      "layouts:", [(l["site"], l["dtype"], l["k_stride"][:2], l["native_layout"], l["kernel_compatible"])
                   for l in R["layouts"]], flush=True)
