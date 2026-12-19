"""Idea 24 client: GSM8K (full test set, 1,319) against a running OpenAI-compatible server, greedy, zero-shot chat.
Stdlib only. Saves per-question correctness so arms can be compared PAIRED (bootstrap CI on the difference).
Usage: python3 gsm24.py --base URL --model M --arm NAME --data test.jsonl --out file.json [--n 1319] [--conc 64]
       python3 gsm24.py --selftest
"""
import argparse, concurrent.futures as cf, json, random, re, time, urllib.error, urllib.request

INSTR = ("Solve the following math problem. Think step by step, then give the final answer on the last line "
         "in the form '#### <number>'.\n\n")


def last_number(s):
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", s)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", s)
    if not m:
        return None
    x = m[-1].replace(",", "")
    try:
        return float(x)
    except ValueError:
        return None


def gold(ans):
    return float(ans.split("####")[-1].strip().replace(",", ""))


def _post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def ask(base, model, q):
    """Chat first. On HTTP 400 (e.g. a Mistral tokenizer that rejects chat_template_kwargs, or no chat template) retry
    without the kwargs, then fall back to /v1/completions with an [INST] prompt. Same path for every arm of a model,
    so paired comparisons stay valid."""
    msgs = [{"role": "user", "content": INSTR + q}]
    tries = [("/v1/chat/completions", {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 768,
                                       "chat_template_kwargs": {"enable_thinking": False}}),
             ("/v1/chat/completions", {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 768}),
             ("/v1/completions", {"model": model, "prompt": "[INST] " + INSTR + q + " [/INST]", "temperature": 0,
                                  "max_tokens": 768})]
    err = None
    for path, body in tries:
        for attempt in range(3):
            try:
                j = _post(base, path, body)
                ch = j["choices"][0]
                return (ch.get("message") or {}).get("content") or ch.get("text") or ""
            except urllib.error.HTTPError as e:
                try:
                    err = f"HTTP {e.code} {path}: {e.read().decode('utf-8', 'ignore')[:200]}"
                except Exception:
                    err = f"HTTP {e.code} {path}"
                if e.code == 400:
                    break          # this request shape is rejected: next shape, no retry
                time.sleep(3)
            except Exception as e:
                err = str(e); time.sleep(3)
    return f"ERROR {err}"


def paired_ci(a, b, iters=2000, seed=0):
    """a, b: lists of 0/1 for the same questions. Returns (mean diff b-a, lo, hi) 95% bootstrap."""
    rng = random.Random(seed); n = len(a); d = [b[i] - a[i] for i in range(n)]
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, means[int(0.025 * iters)], means[int(0.975 * iters)]


def main():
    ap = argparse.ArgumentParser()
    for k in ("base", "model", "arm", "data", "out"):
        ap.add_argument("--" + k)
    ap.add_argument("--n", type=int, default=1319); ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        assert last_number("so 5+5=10\n#### 10") == 10.0 and last_number("#### $1,234.50") == 1234.5
        assert last_number("The answer is 42.") == 42.0 and gold("blah #### 1,000") == 1000.0
        m, lo, hi = paired_ci([1, 0, 1, 1] * 50, [1, 1, 1, 1] * 50); assert 0.2 < m < 0.3 and lo <= m <= hi
        print("SELFTEST GSM24 OK"); return
    rows = [json.loads(l) for l in open(a.data)][: a.n]
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.conc) as ex:
        outs = list(ex.map(lambda r: ask(a.base, a.model, r["question"]), rows))
    corr = []
    for r, o in zip(rows, outs):
        p = last_number(o)
        corr.append(int(p is not None and abs(p - gold(r["answer"])) < 1e-4))
    R = {"arm": a.arm, "model": a.model, "n": len(rows), "acc": round(sum(corr) / len(corr), 4),
         "errors": sum(o.startswith("ERROR") for o in outs), "wall_s": round(time.time() - t0, 1), "correct": corr,
         "samples": outs[:3]}
    print("RESULT GSM24", json.dumps({k: R[k] for k in ("arm", "model", "n", "acc", "errors", "wall_s")}), flush=True)
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
