"""prcheck extra for vLLM PR #74524 (gfx942: pass clean_logits=False to FlyDSL fp8_mqa_logits).
The author measured MI308X (80 CUs) only; this repeats the kernel-time table on MI300X (304 CUs).

usage (inside the container, VLLM_ROCM_USE_AITER=1): python3 bench_74524.py <before|after> <outdir>
Per shape it prints one line:
  EXTRA <shape> direct_true_us=.. direct_false_us=.. speedup=..x wrapper_us=.. inwin_maxdiff=..
- direct_*: aiter.ops.flydsl.flydsl_fp8_mqa_logits with clean_logits True / False (independent of the patch, so the
  before and after runs are two repeats of the same measurement: a noise estimate);
- wrapper_us: vLLM's rocm_fp8_mqa_logits as installed (before: AITER default fill; after: the PR's clean_logits=False);
- inwin_maxdiff: max |True - False| inside each row's [ks, ke) window (the PR claims the fill is never read there: 0).
Shapes follow the PR's table: 32 heads, head dim 128; causal = one sequence, packed = P equal sequences.
"""
import statistics, sys

phase = sys.argv[1] if len(sys.argv) > 1 else "?"
try:
    import torch
    from vllm.platforms import current_platform
    import vllm.v1.attention.ops.rocm_aiter_mla_sparse as sm
    from vllm._aiter_ops import rocm_aiter_ops
except Exception as e:
    print(f"EXTRA_SKIP import failed: {type(e).__name__}: {e}"); sys.exit(0)
arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "?").split(":")[0]
print(f"EXTRA_INFO phase={phase} arch={arch} _ON_GFX942={getattr(sm, '_ON_GFX942', '?')} aiter_enabled={rocm_aiter_ops.is_enabled()}")
try:
    from aiter.ops.flydsl import flydsl_fp8_mqa_logits as fly
except Exception as e:
    print(f"EXTRA_SKIP aiter.ops.flydsl.flydsl_fp8_mqa_logits not importable: {type(e).__name__}: {e}"); sys.exit(0)
if not (getattr(sm, "_ON_GFX942", False) and rocm_aiter_ops.is_enabled()):
    print("EXTRA_WARN the vLLM wrapper will NOT take the gfx942 FlyDSL branch here (needs gfx942 + VLLM_ROCM_USE_AITER=1)")

H, D = 32, 128
SHAPES = [(1024, 8192, 1), (1024, 32768, 1), (1024, 32768, 4), (1024, 65536, 4), (2048, 8192, 8), (1024, 131072, 1)]
fp8 = current_platform.fp8_dtype()


def windows(M, N, P):
    ks = torch.empty(M, dtype=torch.int32); ke = torch.empty(M, dtype=torch.int32)
    sn, sm_ = N // P, M // P
    for g in range(P):
        for r in range(sm_):
            i = g * sm_ + r
            ks[i] = g * sn
            ke[i] = g * sn + (sn - sm_) + r + 1
    return ks.cuda(), ke.cuda()


def timeit(fn, it=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


torch.manual_seed(0)
for M, N, P in SHAPES:
    name = f"{M}x{N}_{'causal' if P == 1 else f'{P}packed'}"
    try:
        q = torch.randn(M, H, D, device="cuda").to(fp8)
        k = torch.randn(N, D, device="cuda").to(fp8)
        sc = torch.rand(N, device="cuda", dtype=torch.float32) + 0.5
        w = torch.randn(M, H, device="cuda", dtype=torch.float32)
        ks, ke = windows(M, N, P)
        lt = fly(q, k, sc, w, ks, ke, clean_logits=True).clone()
        lf = fly(q, k, sc, w, ks, ke, clean_logits=False).clone()
        col = torch.arange(N, device="cuda")[None, :]
        inwin = (col >= ks[:, None].long()) & (col < ke[:, None].long())
        diff = (lt - lf).abs()[inwin]
        md = float(diff.max()) if diff.numel() else 0.0
        t_true = timeit(lambda: fly(q, k, sc, w, ks, ke, clean_logits=True))
        t_false = timeit(lambda: fly(q, k, sc, w, ks, ke, clean_logits=False))
        t_wrap = timeit(lambda: sm.rocm_fp8_mqa_logits(q, (k, sc), w, ks, ke))
        print(f"EXTRA {name} direct_true_us={t_true:.1f} direct_false_us={t_false:.1f} speedup={t_true / t_false:.3f}x "
              f"wrapper_us={t_wrap:.1f} inwin_maxdiff={md:.3g}", flush=True)
        del q, k, sc, w, lt, lf, inwin, diff
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"EXTRA_ERR {name} {type(e).__name__}: {str(e)[:200]}", flush=True)
print("EXTRA_DONE")
