"""Run invfuzz.py while counting what get_moe_padding_mask() returns (None vs a real mask).

PR #65820 only skips padding rows when get_moe_padding_mask() returns a tensor. On 12-07 the padded schedules still
failed after the fix, and the open question to the maintainer was whether the mask is ever populated on the
single-GPU dense CUDA/HIP-graph decode path. The PR imports the function inside the quant functions at call time,
so wrapping the module attribute catches every call. Calls happen in Python, i.e. at trace / graph-capture time and
in eager steps, not on graph replay, so this answers "is the mask ever set for this model", not "per step".

usage: python3 probe_run.py <out_counts.json> <invfuzz args...>
"""
import atexit, json, os, runpy, sys

# engine core in THIS process (invfuzz sets it too, but only after we already imported vllm), else the wrapper
# would live in the parent and never see the engine's calls
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
out = sys.argv[1]
sys.argv = ["invfuzz.py"] + sys.argv[2:]
counts = {"calls": 0, "none": 0, "tensor": 0, "tensor_any_padding": 0, "num_tokens_seen": {}, "error": None}


def dump():
    json.dump(counts, open(out, "w"), indent=1)


atexit.register(dump)
try:
    import vllm.model_executor.layers.fused_moe.router.base_router as br
    orig = br.get_moe_padding_mask

    import torch

    def wrapped(num_tokens, *a, **k):
        m = orig(num_tokens, *a, **k)
        # 2026-12-14 fix: under torch.compile/dynamo tracing num_tokens is symbolic and str()/dict updates break the
        # trace (the 12-14 AFTER run died here, in OUR wrapper, not in the PR). Count only eager calls.
        if torch.compiler.is_compiling():
            counts["traced_calls_skipped"] = True
            return m
        counts["calls"] += 1
        key = str(num_tokens)
        counts["num_tokens_seen"][key] = counts["num_tokens_seen"].get(key, 0) + 1
        if m is None:
            counts["none"] += 1
        else:
            counts["tensor"] += 1
            try:
                if bool(m.any()):
                    counts["tensor_any_padding"] += 1
            except Exception:
                pass          # under tracing .any() may not be concrete
        return m

    br.get_moe_padding_mask = wrapped
except Exception as e:   # symbol moved/absent on this build: still run the fuzzer, record why
    counts["error"] = f"{type(e).__name__}: {e}"

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "invfuzz.py"), run_name="__main__")
