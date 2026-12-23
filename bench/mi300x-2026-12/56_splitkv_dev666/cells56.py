#!/usr/bin/env python3
"""56 end-to-end cells: census fallback groups x {stock ROCM_ATTN, ROCM_ATTN + split-KV, AITER unified}.
Reuses 49_census/cells.py (models, groups, exact launcher). The split arm differs from stock ONLY by VZ56_SPLIT=1
(+ VZ56_RULE): same installed (patched) vLLM file, same flags.
usage: cells56.py <FAST|FULL> <rule.json>  -> JSON lines;  cells56.py selftest"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "49_census"))
import cells as C  # noqa: E402

FAST = ["ministral.fp8", "phi3mini.base", "qwen3.bs64", "graniteh.base", "olmo3.base"]
FULL = FAST + ["ministral.base", "qwen25.bs64", "phi2.base", "graniteh.fp8"]


def cells56(mode, rule):
    allc = {c["id"]: c for c in C.cells("FULL")}
    out = []
    for g in (FULL if mode == "FULL" else FAST):
        base = allc[f"{g}.ROCM_ATTN"]
        mp = C.MODELS[base["model_key"]][1]["maxpos"]
        lens = {"c1": base["in_len"], "c8": min(4096, mp - 512), "c32": min(2048, mp - 384)}
        for arm in ("stock", "split", "aiter"):
            c = json.loads(json.dumps(allc[f"{g}.{'ROCM_AITER_UNIFIED_ATTN' if arm == 'aiter' else 'ROCM_ATTN'}"]))
            if arm != "aiter":
                c["env"]["VZ56_SPLIT"] = "1" if arm == "split" else "0"
            if arm == "split":
                c["env"]["VZ56_RULE"] = rule
            c["id"] = f"{g}.{arm}"; c["arm"] = arm; c["lens"] = lens
            out.append(c)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        F = cells56("FULL", "/r.json")
        assert len(F) == 27 and len({c["id"] for c in F}) == 27
        s = [c for c in F if c["id"] == "phi2.base.split"][0]
        assert s["env"] == {"VZ56_SPLIT": "1", "VZ56_RULE": "/r.json"} and "--attention-backend" in s["args"]
        assert s["lens"]["c32"] + 128 <= s["max_len"] and s["lens"]["c8"] + 128 <= s["max_len"], s["lens"]
        a = [c for c in F if c["id"] == "graniteh.base.aiter"][0]
        assert "VZ56_SPLIT" not in a["env"] and "ROCM_AITER_UNIFIED_ATTN" in a["args"]
        L = C.launcher(s, 8001, "/x", "/hf", "56")
        assert "VZ56_SPLIT=1" in L and "/x/56_phi2.base.split.server.log" in L, L
        print("selftest OK: FAST", len(cells56("FAST", "r")), "FULL", len(F))
    else:
        for c in cells56(sys.argv[1], sys.argv[2]):
            print(json.dumps(c))
