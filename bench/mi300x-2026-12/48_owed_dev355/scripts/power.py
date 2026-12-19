#!/usr/bin/env python3
"""GPU board power sampler for energy per token (stdlib only, runs on the droplet HOST).

  power.py probe                      -> prints "SOURCE <name> <watts>" or "SOURCE none" (exit 1)
  power.py idle <out.json> [secs]     -> mean idle watts over secs (default 10)
  power.py sample <out.csv> <stopfile> -> "t_unix,watts" every ~0.5 s until stopfile exists (or 2 h)
  power.py attach <bench.json> <csv>  -> adds power_avg_w, power_n, energy_j, j_per_out_tok to a vllm bench result

Sources, first that works: amdgpu hwmon sysfs (power1_average / power1_input, microwatts), `amd-smi metric -p
--json`, `rocm-smi --showpower --json` (both on the host or in $VZ_CONTAINER). Board power includes idle draw;
idle watts are recorded separately so both total and above-idle energy can be reported.
Energy for a bench = mean watts over the LAST `duration` seconds of samples (the bench ends right before the
sampler is stopped) x duration.
"""
import glob, json, os, re, subprocess, sys, time

GPU = os.environ.get("VZ_POWER_GPU", "0")          # index among amdgpu devices that report power


def _hwmon_files():
    out = []
    for card in sorted(glob.glob("/sys/class/drm/card*/device")):
        try:
            if "amdgpu" not in os.path.realpath(os.path.join(card, "driver")):
                continue
        except OSError:
            continue
        for hw in sorted(glob.glob(os.path.join(card, "hwmon", "hwmon*"))):
            for name in ("power1_average", "power1_input"):
                f = os.path.join(hw, name)
                if os.path.exists(f):
                    out.append(f)
                    break
    return out


def _num_w(text):
    """First plausible watt value in tool output (JSON or text)."""
    for m in re.finditer(r'"?(?:socket_power|average_socket_power|current_socket_power|power|value|'
                         r'Average Graphics Package Power \(W\)|Current Socket Graphics Package Power \(W\))"?\s*[:=]\s*"?([0-9]+(?:\.[0-9]+)?)',
                         text, re.I):
        w = float(m.group(1))
        if 20 <= w <= 2000:
            return w
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*W\b", text)
    return float(m.group(1)) if m and 20 <= float(m.group(1)) <= 2000 else None


def _cmd(args):
    cont = os.environ.get("VZ_CONTAINER")
    tries = [args]
    if cont:
        tries.append(["docker", "exec", cont] + args)
    for a in tries:
        try:
            r = subprocess.run(a, capture_output=True, text=True, timeout=10)
            w = _num_w(r.stdout)
            if w:
                return a, w
        except Exception:
            pass
    return None, None


def make_reader():
    if os.environ.get("VZ_POWER_FAKE_W"):          # dry runs on a machine without a GPU
        fw = float(os.environ["VZ_POWER_FAKE_W"])
        return "fake", lambda: fw
    files = _hwmon_files()
    if files:
        f = files[min(int(GPU), len(files) - 1)]
        def rd():
            with open(f) as h:
                return int(h.read().strip()) / 1e6
        try:
            w = rd()
            if 20 <= w <= 2000:
                return "sysfs:" + f, rd
        except Exception:
            pass
    for args in (["amd-smi", "metric", "-p", "-g", GPU, "--json"], ["rocm-smi", "-d", GPU, "--showpower", "--json"]):
        a, w = _cmd(args)
        if a:
            def rd(a=a):
                r = subprocess.run(a, capture_output=True, text=True, timeout=10)
                return _num_w(r.stdout)
            return " ".join(a[:4]), rd
    return None, None


def main():
    op = sys.argv[1]
    if op == "attach":
        bj, csv = sys.argv[2], sys.argv[3]
        try:
            d = json.load(open(bj))
        except Exception:
            print(f"[power] no bench json {bj}"); return 0
        rows = []
        if os.path.exists(csv):
            for ln in open(csv):
                try:
                    t, w = ln.split(","); rows.append((float(t), float(w)))
                except ValueError:
                    pass
        dur = float(d.get("duration") or 0)
        if not rows or dur <= 0:
            print(f"[power] {os.path.basename(bj)}: no samples"); return 0
        t_end = rows[-1][0]
        win = [w for t, w in rows if t >= t_end - dur] or [rows[-1][1]]
        avg = sum(win) / len(win)
        e = avg * dur
        out_tok = d.get("total_output_tokens") or 0
        d.update(power_avg_w=round(avg, 1), power_n=len(win), energy_j=round(e, 1),
                 j_per_out_tok=round(e / out_tok, 4) if out_tok else None)
        json.dump(d, open(bj, "w"), indent=1)
        print(f"[power] {os.path.basename(bj)}: {avg:.0f} W x {dur:.1f} s, {d['j_per_out_tok']} J/output token ({len(win)} samples)")
        return 0
    name, rd = make_reader()
    if op == "probe":
        if not rd:
            print("SOURCE none"); return 1
        print(f"SOURCE {name} {rd():.1f}"); return 0
    if not rd:
        print("[power] no power source"); return 1
    if op == "idle":
        secs = float(sys.argv[3]) if len(sys.argv) > 3 else 10
        vals, t0 = [], time.time()
        while time.time() - t0 < secs:
            v = rd()
            if v: vals.append(v)
            time.sleep(0.5)
        r = {"source": name, "idle_w": round(sum(vals) / len(vals), 1) if vals else None, "n": len(vals)}
        json.dump(r, open(sys.argv[2], "w")); print(f"[power] idle {r['idle_w']} W ({name})"); return 0
    if op == "sample":
        out, stop = sys.argv[2], sys.argv[3]
        t0 = time.time()
        with open(out, "w") as h:
            while not os.path.exists(stop) and time.time() - t0 < 7200:
                try:
                    v = rd()
                    if v:
                        h.write(f"{time.time():.3f},{v:.1f}\n"); h.flush()
                except Exception:
                    pass
                time.sleep(0.5)
        return 0
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main())
