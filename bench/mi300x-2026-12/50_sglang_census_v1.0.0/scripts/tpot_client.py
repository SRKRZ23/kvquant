#!/usr/bin/env python3
"""Fallback TPOT client (stdlib + the model's tokenizer), used only if the vLLM container cannot reach the SGLang
server through the docker bridge gateway. Sends N sequential streamed /v1/completions requests with a prompt of
exactly <in_len> random token ids, 128 output tokens (ignore_eos), and writes vLLM-bench-like keys.
usage: tpot_client.py --base URL --model M --in-len L --out-len 128 --n 4 --out file.json"""
import argparse, json, random, time, urllib.request

ap = argparse.ArgumentParser()
for k in ("base", "model", "out"):
    ap.add_argument("--" + k)
ap.add_argument("--in-len", type=int); ap.add_argument("--out-len", type=int, default=128); ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()
try:
    from transformers import AutoTokenizer
    vocab = AutoTokenizer.from_pretrained(a.model).vocab_size
except Exception:
    vocab = 30000
rng = random.Random(0)
tpots, ttfts, fails = [], [], 0
for i in range(a.n):
    ids = [rng.randrange(100, vocab - 100) for _ in range(a.in_len)]
    body = {"model": a.model, "prompt": ids, "max_tokens": a.out_len, "temperature": 0, "stream": True, "ignore_eos": True}
    req = urllib.request.Request(a.base + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); stamps = []
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.decode().strip()
                if line.startswith("data:") and "[DONE]" not in line:
                    stamps.append(time.time())
    except Exception:
        fails += 1; continue
    if len(stamps) >= 2:
        ttfts.append((stamps[0] - t0) * 1e3); tpots.append((stamps[-1] - stamps[0]) * 1e3 / (len(stamps) - 1))
R = {"client": "stdlib", "mean_tpot_ms": sum(tpots) / len(tpots) if tpots else None,
     "mean_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else None, "completed": len(tpots), "failed": fails}
json.dump(R, open(a.out, "w")); print("RESULT TPOT_CLIENT", json.dumps(R))
