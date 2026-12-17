#!/usr/bin/env python3
"""Long-context retrieval accuracy (multi-key needle-in-a-haystack) against a running vLLM server.

Haystack = the Python standard library source of the machine running this (deterministic for one image; its
sha256 is recorded). K needles like
    # REGISTRY: the access code for vault "ORCHID" is 418207.
are inserted at random depths; the model must return ALL codes as JSON. Score = fraction of codes exactly right.
Prompts are sized with the server's own tokenizer (/tokenize) so "128K" really means ~128K tokens.

stdlib only.  usage:
  python3 niah.py --base http://127.0.0.1:8000 --ctx 131072 --trials 6 --out res.json --label fp8
"""
import argparse, concurrent.futures as cf, hashlib, json, os, random, re, sysconfig, time, urllib.request

NAMES = ["ORCHID", "BASALT", "KESTREL", "MERIDIAN", "TUNDRA", "SAFFRON", "QUASAR", "LANTERN", "CINDER", "HALCYON",
         "JUNIPER", "OBSIDIAN"]


def post(base, path, obj, timeout):
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def haystack_lines(max_chars):
    root = sysconfig.get_paths()["stdlib"]
    files = []
    for d, sub, fs in os.walk(root):
        sub[:] = sorted(s for s in sub if s not in ("test", "tests", "idlelib", "site-packages", "__pycache__"))
        files += [os.path.join(d, f) for f in sorted(fs) if f.endswith(".py")]
    out, n, h = [], 0, hashlib.sha256()
    for f in files:
        try:
            txt = open(f, encoding="utf-8").read()
        except Exception:
            continue
        txt = "".join(c for c in txt if c.isprintable() or c in "\n\t")
        h.update(txt.encode())
        out += txt.splitlines(); n += len(txt)
        if n >= max_chars:
            break
    return out, h.hexdigest()[:16]


def build(lines, n_chars, needles, depths):
    body, total = [], 0
    for l in lines:
        if total >= n_chars:
            break
        body.append(l); total += len(l) + 1
    for (name, code), d in sorted(zip(needles, depths), key=lambda x: -x[1]):
        body.insert(int(d * len(body)), f'# REGISTRY: the access code for vault "{name}" is {code}.')
    return "\n".join(body)


def question(names):
    keys = ", ".join(f'"{n}"' for n in names)
    return ("\n\n----- END OF DUMP -----\nThe dump above contains comment lines that start with '# REGISTRY:' and give "
            f"access codes for vaults. Give the access code of each of these vaults: {keys}.\n"
            'Answer with ONE JSON object only, mapping vault name to its 6-digit code as a string, e.g. {"NAME": "123456"}.')


def make_prompt(lines, n_chars, needles, depths):
    return ("Below is a large dump of Python source code.\n----- BEGIN DUMP -----\n"
            + build(lines, n_chars, needles, depths) + question([n for n, _ in needles]))


def score(reply, needles):
    reply = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    got = {}
    m = re.search(r"\{.*\}", reply, re.S)
    if m:
        try:
            got = {str(k).upper(): str(v).strip() for k, v in json.loads(m.group(0)).items()}
        except Exception:
            got = {}
    if not got:  # fallback: NAME ... 6 digits anywhere
        for n, _ in needles:
            mm = re.search(n + r'\D{0,20}(\d{6})', reply)
            if mm:
                got[n] = mm.group(1)
    return [got.get(n) == c for n, c in needles]   # per-needle hits (same order as needles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--ctx", type=int, required=True, help="target prompt length in tokens (model max-model-len >= ctx)")
    ap.add_argument("--margin", type=int, default=1536, help="tokens left for chat template + answer")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--k", type=int, default=4, help="needles per prompt")
    ap.add_argument("--conc", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    model = a.model or json.loads(urllib.request.urlopen(a.base.rstrip("/") + "/v1/models", timeout=30).read())["data"][0]["id"]
    target = a.ctx - a.margin
    lines, hay_sha = haystack_lines(max_chars=target * 6)

    def ntok(text):
        return post(a.base, "/tokenize", {"model": model, "prompt": text}, 600)["count"]

    # size once with the real tokenizer (same haystack + needle count for every trial -> same length)
    rng = random.Random(a.seed)
    probe_needles = [(n, "000000") for n in NAMES[: a.k]]
    chars = target * 3
    for _ in range(5):
        t = ntok(make_prompt(lines, chars, probe_needles, [0.5] * a.k))
        if target * 0.97 <= t <= target:
            break
        chars = int(chars * target / t * (0.995 if t > target else 1.0))
    print(f"[niah] ctx={a.ctx} target={target} tok -> {chars} chars = {t} tokens (haystack sha {hay_sha}), model={model}", flush=True)
    if t > target * 1.02:
        raise SystemExit(f"could not size prompt under target ({t} > {target})")

    trials = []
    for i in range(a.trials):
        names = rng.sample(NAMES, a.k)
        needles = [(n, f"{rng.randrange(100000, 1000000)}") for n in names]
        depths = [rng.uniform(0.02, 0.98) for _ in names]
        trials.append((i, needles, depths))

    def run(tr):
        i, needles, depths = tr
        p = make_prompt(lines, chars, needles, depths)
        t0 = time.time()
        try:
            d = post(a.base, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": p}],
                                                      "max_tokens": 200, "temperature": 0}, a.timeout)
            reply = d["choices"][0]["message"].get("content") or ""
            pt = (d.get("usage") or {}).get("prompt_tokens", 0); err = None
        except Exception as e:
            reply, pt, err = "", 0, f"{type(e).__name__}: {str(e)[:200]}"
        hits = score(reply, needles)
        s = sum(hits) / len(hits)
        # per-needle hits + depths let the summary count FLIPS vs bf16 by evidence position (same seed -> same needles)
        return {"trial": i, "score": s, "hits": hits, "prompt_tokens": pt, "latency_s": round(time.time() - t0, 1),
                "depths": [round(x, 3) for x in depths], "needles": needles, "reply": reply[:300], "error": err}

    res = []
    with cf.ThreadPoolExecutor(max_workers=a.conc) as ex:
        for r in ex.map(run, trials):
            res.append(r)
            print(f"  trial {r['trial']}: score={r['score']:.2f} prompt_tokens={r['prompt_tokens']} {r['latency_s']}s "
                  f"{('ERR ' + r['error']) if r['error'] else ''}", flush=True)
    ok = [r for r in res if not r["error"]]
    summ = {"label": a.label, "model": model, "ctx": a.ctx, "prompt_tokens_sized": t, "k": a.k, "trials": len(res),
            "errors": len(res) - len(ok), "accuracy": round(sum(r["score"] for r in res) / max(1, len(res)), 4),
            "latency_p50_s": sorted(r["latency_s"] for r in res)[len(res) // 2] if res else 0, "haystack_sha": hay_sha}
    print("[niah] SUMMARY " + json.dumps(summ), flush=True)
    if a.out:
        json.dump({"summary": summ, "trials": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
