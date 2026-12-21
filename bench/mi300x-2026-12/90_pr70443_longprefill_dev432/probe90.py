"""Long-prefill probe for idea 90: one request per prompt length (token ids, so the length is exact), max_tokens 4,
sequential. Dummy weights -> output is noise; this checks whether the prefill completes and how long it takes.
After each request it checks the server is still alive (/health). Prints 'P90 <len> OK|ERR ...' and 'P90_DONE'.
usage: python probe90.py <port> <model> <len> [<len> ...]
"""
import json, random, sys, time, urllib.request

port, model, lens = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
rng = random.Random(90)


def health():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10).status == 200
    except Exception:
        return False


for n in lens:
    ids = [rng.randint(1000, 20000) for _ in range(n)]
    body = json.dumps({"model": model, "prompt": ids, "max_tokens": 4, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=900))
        u = r.get("usage", {})
        print(f"P90 {n} OK prompt_tokens={u.get('prompt_tokens')} secs={time.time() - t:.2f} alive={health()}", flush=True)
    except Exception as ex:
        body = ""
        try:
            body = ex.read().decode()[:300]
        except Exception:
            pass
        print(f"P90 {n} ERR secs={time.time() - t:.2f} {type(ex).__name__}: {str(ex)[:200]} {body} alive={health()}", flush=True)
        if not health():
            print("P90 server died", flush=True)
            break
print("P90_DONE", flush=True)
