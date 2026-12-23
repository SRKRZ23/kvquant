#!/usr/bin/env python3
"""Mac-side check (numpy, no GPU): the per-tile online-softmax update + the segment merge in splitkv.py reproduce
exact softmax attention, including empty segments, a sliding window that skips tiles, and attention sinks."""
import numpy as np

def tile_pass(q, K, V, lo, hi, tile, L, sw):
    M = np.full(q.shape[0], -np.inf); Ls = np.zeros(q.shape[0]); acc = np.zeros((q.shape[0], V.shape[1]))
    for j in range(lo, hi):
        idx = np.arange(j * tile, (j + 1) * tile)
        s = np.where(idx[None, :] < L, q @ K[np.minimum(idx, L - 1)].T, -np.inf)
        if sw > 0:
            s = np.where(((L - 1) - idx)[None, :] < sw, s, -10000.0)
        mj = np.maximum(M, s.max(1)); p = np.exp(s - mj[:, None]); p[mj == -np.inf] = 0
        a = np.exp(M - mj); a[M == -np.inf] = 0
        acc = acc * a[:, None] + p @ V[np.minimum(idx, L - 1)]; Ls = Ls * a + p.sum(1); M = mj
    return M, Ls, acc

def split(q, K, V, L, tile, S, sw, sink=None):
    nb = -(-L // tile); sb = max(L - sw, 0) // tile if sw > 0 else 0
    tps = -(-(nb - sb) // S)
    parts = [tile_pass(q, K, V, sb + s * tps, min(sb + s * tps + tps, nb), tile, L, sw) for s in range(S)]
    m = np.stack([p[0] for p in parts], 1); l = np.stack([p[1] for p in parts], 1); A = np.stack([p[2] for p in parts], 1)
    mm = m.max(1)
    if sink is not None: mm = np.maximum(mm, sink)
    w = np.where(m == -np.inf, 0, np.exp(m - mm[:, None]))
    Lt = (l * w).sum(1) + (np.exp(sink - mm) if sink is not None else 0)
    return (A * w[:, :, None]).sum(1) / (Lt[:, None] + 1e-10)

def exact(q, K, V, L, sw, sink=None):
    s = q @ K[:L].T
    if sw > 0: s = np.where(((L - 1) - np.arange(L))[None, :] < sw, s, -np.inf)
    if sink is not None: s = np.concatenate([s, sink[:, None]], 1); Vx = np.concatenate([V[:L], np.zeros((1, V.shape[1]))])
    else: Vx = V[:L]
    p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return p @ Vx

rng = np.random.default_rng(0); worst = 0
for L, tile, S, sw, sk in [(1000, 16, 8, 0, False), (37, 16, 16, 0, False), (2048, 32, 64, 0, False), (3584, 16, 8, 2047, False),
                           (5000, 64, 4, 1000, True), (17, 16, 4, 0, True), (400, 32, 2, 0, False)]:
    q = rng.normal(size=(4, 64)) * 0.3; K = rng.normal(size=(L, 64)); V = rng.normal(size=(L, 64))
    sink = rng.normal(size=4) if sk else None
    e = np.abs(split(q, K, V, L, tile, S, sw, sink) - exact(q, K, V, L, sw, sink)).max(); worst = max(worst, e)
    print(f"L={L} tile={tile} S={S} sw={sw} sinks={sk}: max err {e:.2e}")
assert worst < 1e-9, worst
print("MERGE MATH OK")
