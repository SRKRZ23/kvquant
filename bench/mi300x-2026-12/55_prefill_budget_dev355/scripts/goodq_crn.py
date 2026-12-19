#!/usr/bin/env python3
"""Per-question goodput: answered correctly AND on time, under an IDENTICAL arrival schedule for every KV format.

Design from Tim Urista's review of the Medium article (2026-12-11):
  * one row per question with two flags: `correct` (all K needle codes exact) and `on_time` (TTFT and TPOT within the
    deadline); the number to compare across formats is the count where both are true;
  * every format replays the same arrivals (seeded exponential gaps -> fixed send times, same order, same prompts),
    open loop: a format that drains slower queues up, it does not get gentler traffic;
  * a request that errors out or is not finished `--req-timeout` s after its arrival is kept as a failure
    (correct = on_time = False, `missing` = True), so it stays in the denominator.
Raw per-request times are saved, so any other deadline can be applied offline (goodq_summary.py does a sensitivity
table). Each prompt starts with a unique request line, so prefix caching cannot share prefill between questions.

stdlib only. usage:
  python3 goodq.py --base http://127.0.0.1:8000 --ctx 131072 --n 10 --mean-gap 12 --label fp8 --out res.json
"""
import argparse, hashlib, json, os, random, sys, threading, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "07_longctx_kv_tradeoff"))  # niah.py lives with goodq.py
from niah import NAMES, haystack_lines, make_prompt, post, score


def stream_chat(base, model, prompt, max_tokens, budget_s, min_tokens=0):
    """Streamed chat completion. Returns dict with ttft_s, e2e_s, tpot_ms, out_tokens, reply, error, missing,
    gaps (every pause > 0.3 s between streamed chunks: [s after first token, gap s]) and max_gap_s."""
    t0 = time.time()
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    if min_tokens:
        body["min_tokens"] = min_tokens   # vLLM sampling param: forces a longer answer without changing the prompt
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    first = last = None
    parts, usage, err, done = [], {}, None, False
    gaps, max_gap = [], 0.0
    try:
        # per-socket-op timeout = remaining budget: a stuck prefill raises at the deadline
        with urllib.request.urlopen(req, timeout=budget_s) as r:
            for raw in r:
                now = time.time()
                if now - t0 > budget_s:
                    err = "client deadline"; break          # closing the stream makes vLLM abort the request
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True; break
                ch = json.loads(data)
                if ch.get("usage"):
                    usage = ch["usage"]
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    txt = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if txt:
                        if first is None:
                            first = now
                        else:
                            gp = now - last
                            max_gap = max(max_gap, gp)
                            if gp > 0.3:
                                gaps.append([round(last - first, 2), round(gp, 3)])
                        last = now
                        parts.append(d.get("content") or "")
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:200]}"
    n_out = int(usage.get("completion_tokens") or 0)
    ttft = (first - t0) if first else None
    tpot = ((last - first) / (n_out - 1) * 1000) if (first and last and n_out > 1) else (0.0 if first else None)
    missing = not done or err is not None
    return {"ttft_s": None if ttft is None else round(ttft, 3), "tpot_ms": None if tpot is None else round(tpot, 2),
            "e2e_s": round(time.time() - t0, 3), "out_tokens": n_out, "prompt_tokens": usage.get("prompt_tokens", 0),
            "reply": "".join(parts), "error": err, "missing": missing, "gaps": gaps, "max_gap_s": round(max_gap, 3)}


def wait_idle(base, max_s=900):
    """Wait until the server has no running/waiting requests (abandoned requests must not leak into the next run)."""
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            m = urllib.request.urlopen(base.rstrip("/") + "/metrics", timeout=10).read().decode()
            busy = 0.0
            for l in m.splitlines():
                if l.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting")):
                    busy += float(l.rsplit(" ", 1)[1])
            if busy == 0:
                return round(time.time() - t0, 1)
        except Exception:
            return -1
        time.sleep(5)
    return -2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--margin", type=int, default=1536)
    ap.add_argument("--n", type=int, default=10, help="questions (= requests)")
    ap.add_argument("--k", type=int, default=4, help="needles per question")
    ap.add_argument("--mean-gap", type=float, required=True, help="mean seconds between arrivals (exponential)")
    ap.add_argument("--tag", default="", help="prefix for the unique request line (differs per rate -> no prefix-cache reuse across rates)")
    ap.add_argument("--seed", type=int, default=11, help="same seed for every format -> same questions + arrivals")
    ap.add_argument("--req-timeout", type=float, default=600, help="s after its arrival; later = missing")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--min-tokens", type=int, default=0, help="vLLM min_tokens (0 = off): longer answers, same prompts")
    ap.add_argument("--ttft-s", type=float, default=None, help="deadline (default 30 s at 128K, 60 s at 256K)")
    ap.add_argument("--tpot-ms", type=float, default=100.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.ttft_s is None:
        a.ttft_s = 30.0 if a.ctx <= 131072 else 60.0

    model = a.model or json.loads(urllib.request.urlopen(a.base.rstrip("/") + "/v1/models", timeout=30).read())["data"][0]["id"]
    target = a.ctx - a.margin
    lines, hay_sha = haystack_lines(max_chars=target * 6)
    ntok = lambda text: post(a.base, "/tokenize", {"model": model, "prompt": text}, 600)["count"]

    # questions + arrivals depend only on --seed/--n/--k/--mean-gap -> identical for every format
    rng = random.Random(a.seed)
    qs, t = [], 0.0
    for i in range(a.n):
        names = rng.sample(NAMES, a.k)
        needles = [(nm, f"{rng.randrange(100000, 1000000)}") for nm in names]
        depths = [rng.uniform(0.02, 0.98) for _ in names]
        qs.append({"q": i, "arrival_s": round(t, 3), "needles": needles, "depths": [round(d, 3) for d in depths],
                   "salt": f"{rng.getrandbits(64):016x}"})
        t += rng.expovariate(1.0) * a.mean_gap   # CRN: same unit schedule for every rate, scaled exactly by --mean-gap

    def prompt(q, chars):
        return f"Request {a.tag}{q['salt']}.\n" + make_prompt(lines, chars, q["needles"], q["depths"])

    chars, tk = target * 3, 0
    probe = {"salt": "0" * 16, "needles": [(nm, "000000") for nm in NAMES[: a.k]], "depths": [0.5] * a.k}
    for _ in range(6):
        tk = ntok(prompt(probe, chars))
        if target * 0.97 <= tk <= target:
            break
        chars = int(chars * target / tk * (0.995 if tk > target else 1.0))
    if tk > target * 1.02:
        raise SystemExit(f"could not size prompt under target ({tk} > {target})")
    prompts = [prompt(q, chars) for q in qs]
    for q, p in zip(qs, prompts):
        q["prompt_sha"] = hashlib.sha256(p.encode()).hexdigest()[:16]
    print(f"[goodq] {a.label} ctx={a.ctx} n={a.n} k={a.k} gap={a.mean_gap}s seed={a.seed} prompt={tk} tok "
          f"deadline ttft<={a.ttft_s}s tpot<={a.tpot_ms}ms timeout={a.req_timeout}s model={model}", flush=True)

    idle_before = wait_idle(a.base)
    rows = [None] * a.n
    t0 = time.time()

    def worker(i):
        q = qs[i]
        time.sleep(max(0.0, t0 + q["arrival_s"] - time.time()))
        late = round(time.time() - (t0 + q["arrival_s"]), 3)
        r = stream_chat(a.base, model, prompts[i], a.max_tokens, a.req_timeout, a.min_tokens)
        hits = score(r["reply"], q["needles"]) if not r["missing"] else [False] * a.k
        r["reply"] = r["reply"][:400]
        correct = all(hits) and not r["missing"]
        on_time = (not r["missing"] and r["ttft_s"] is not None and r["ttft_s"] <= a.ttft_s
                   and r["tpot_ms"] is not None and r["tpot_ms"] <= a.tpot_ms)
        rows[i] = {**{k: q[k] for k in ("q", "arrival_s", "depths", "needles", "prompt_sha")}, "send_late_s": late,
                   **r, "hits": hits, "correct": correct, "on_time": on_time, "good": correct and on_time}
        print(f"  q{i:02d} arr={q['arrival_s']:7.1f}s ttft={r['ttft_s']} tpot={r['tpot_ms']} hits={sum(hits)}/{a.k} "
              f"{'GOOD' if rows[i]['good'] else ('MISSING ' + str(r['error'])) if r['missing'] else 'bad'}", flush=True)

    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(a.n)]
    for th in ths:
        th.start()
    hard_end = t0 + qs[-1]["arrival_s"] + a.req_timeout + 60
    for th in ths:
        th.join(timeout=max(0.0, hard_end - time.time()))
    for i in range(a.n):   # a thread that never returned = missing, kept in the denominator
        if rows[i] is None:
            q = qs[i]
            rows[i] = {**{k: q[k] for k in ("q", "arrival_s", "depths", "needles", "prompt_sha")}, "send_late_s": None,
                       "ttft_s": None, "tpot_ms": None, "e2e_s": None, "out_tokens": 0, "prompt_tokens": 0, "reply": "",
                       "error": "thread did not return", "missing": True, "gaps": [], "max_gap_s": None, "hits": [False] * a.k,
                       "correct": False, "on_time": False, "good": False}
    wall = round(time.time() - t0, 1)
    idle_after = wait_idle(a.base)

    n = a.n
    summ = {"label": a.label, "model": model, "ctx": a.ctx, "prompt_tokens_sized": tk, "n": n, "k": a.k,
            "seed": a.seed, "mean_gap_s": a.mean_gap, "max_tokens": a.max_tokens, "min_tokens": a.min_tokens, "deadline": {"ttft_s": a.ttft_s, "tpot_ms": a.tpot_ms},
            "req_timeout_s": a.req_timeout, "haystack_sha": hay_sha,
            "schedule_sha": hashlib.sha256(json.dumps([(q["arrival_s"], q["prompt_sha"]) for q in qs]).encode()).hexdigest()[:16],
            "correct": sum(r["correct"] for r in rows), "on_time": sum(r["on_time"] for r in rows),
            "good": sum(r["good"] for r in rows), "missing": sum(r["missing"] for r in rows),
            "wall_s": wall, "idle_wait_before_s": idle_before, "idle_wait_after_s": idle_after}
    print("[goodq] SUMMARY " + json.dumps(summ), flush=True)
    if a.out:
        json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
