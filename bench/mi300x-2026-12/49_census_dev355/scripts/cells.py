#!/usr/bin/env python3
"""ROCm Fast-Path Census (vLLM): the cell matrix.

A cell = (model, group, backend). A group fixes everything except the attention backend (KV dtype, block size,
features), so within a group the cells answer: which backend does vLLM pick (auto), and is there a faster one?
Every model was checked on HF 2026-12-18: exists, not gated. Config facts (head dim, GQA, sliding window) drive the
EXPECTED reasons the ROCm HIP paged-attention kernel is skipped (see expected_reasons), which summarize_49 compares
with what the server log says.

usage: cells.py <FAST|FULL> [--json]       -> prints cells as JSON lines (run.sh reads them)
       cells.py selftest
"""
import json, shlex, sys

# model key -> (HF id, facts). in_len = decode context for the c1 TPOT probe (fits max_position with room).
MODELS = {
    "qwen25":    ("Qwen/Qwen2.5-7B-Instruct", dict(hd=128, gqa=7, sw=False, sinks=False, hybrid=False, mla=False, maxpos=32768)),
    "qwen3":     ("Qwen/Qwen3-8B", dict(hd=128, gqa=4, sw=False, sinks=False, hybrid=False, mla=False, maxpos=40960)),
    "ministral": ("mistralai/Ministral-8B-Instruct-2410", dict(hd=128, gqa=4, sw=True, sinks=False, hybrid=False, mla=False, maxpos=32768)),
    "olmo3":     ("allenai/Olmo-3-7B-Instruct", dict(hd=128, gqa=1, sw=True, sinks=False, hybrid=False, mla=False, maxpos=65536)),
    "phi3mini":  ("microsoft/Phi-3-mini-4k-instruct", dict(hd=96, gqa=1, sw=True, sinks=False, hybrid=False, mla=False, maxpos=4096)),
    "phi2":      ("microsoft/phi-2", dict(hd=80, gqa=1, sw=False, sinks=False, hybrid=False, mla=False, maxpos=2048)),
    "gptoss":    ("openai/gpt-oss-20b", dict(hd=64, gqa=8, sw=True, sinks=True, hybrid=False, mla=False, maxpos=131072)),
    "graniteh":  ("ibm-granite/granite-4.0-h-tiny", dict(hd=128, gqa=3, sw=False, sinks=False, hybrid=True, mla=False, maxpos=131072)),
    "dsv2lite":  ("deepseek-ai/DeepSeek-V2-Lite-Chat", dict(hd=128, gqa=1, sw=False, sinks=False, hybrid=False, mla=True, maxpos=163840)),
    # AMD's own FP8 (weights + static fp8 KV scales) 70B for MI300X: 72.7 GB, fits ONE card with ~95 GB left for KV.
    # big=True: only the 3 core backends even in FULL (each load ~3-4 min).
    "llama70":   ("amd/Llama-3.3-70B-Instruct-FP8-KV", dict(hd=128, gqa=8, sw=False, sinks=False, hybrid=False, mla=False,
                                                         maxpos=131072, big=True)),
}

# group key -> (extra vllm args, extra env, label)
GROUPS = {
    "base":     ([], {}, "defaults"),
    "fp8":      (["--kv-cache-dtype", "fp8"], {}, "fp8 KV"),
    "fp8skip0": (["--kv-cache-dtype", "fp8", "--kv-cache-dtype-skip-layers", "0"], {}, "fp8 KV, layer 0 bf16"),
    "bs64":     (["--block-size", "64"], {}, "--block-size 64"),
    # 4-bit KV (UltraQuant; ROCm auto-selection merged in #70169): ~4x KV tokens vs bf16, the "more users per GPU" lever
    "uq4":      (["--kv-cache-dtype", "ultraquant_4bit"], {}, "4-bit KV (ultraquant_4bit)"),
    "spec":     (["--speculative-config", json.dumps({"method": "ngram", "num_speculative_tokens": 3,
                                                       "prompt_lookup_max": 4})], {}, "ngram spec decode (3 tokens)"),
}

MHA_BACKENDS_FAST = ["auto", "ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN"]
MHA_BACKENDS_FULL = ["auto", "ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN", "TRITON_ATTN", "aiter_env"]
MLA_BACKENDS = ["auto", "TRITON_MLA", "ROCM_AITER_MLA"]
# groups whose KV format only some backends read: run auto + the backends that can, not the whole list
GROUP_BACKENDS = {"uq4": ["auto", "TRITON_ATTN"]}

PLAN_FULL = [("qwen25", ["base", "fp8", "fp8skip0", "bs64", "uq4"]), ("qwen3", ["base", "spec", "bs64"]),
             ("ministral", ["base", "fp8"]), ("olmo3", ["base"]), ("phi3mini", ["base"]), ("phi2", ["base"]),
             ("gptoss", ["base"]), ("graniteh", ["base", "fp8"]), ("dsv2lite", ["base"]), ("llama70", ["fp8"])]
PLAN_FAST = [("qwen25", ["base", "fp8skip0", "bs64", "uq4"]), ("ministral", ["base"]), ("phi3mini", ["base"]),
             ("gptoss", ["base"]), ("graniteh", ["base"])]


def expected_reasons(facts, group):
    """Why the HIP paged-attention kernel (use_rocm_custom_paged_attention on CDNA + the decode-gate checks) should be
    skipped for this model/group. Mirrors vllm/platforms/rocm.py on main 2026-12-18 (9d96fcd57)."""
    r = []
    if facts["mla"]:
        return ["MLA model (ROCM_ATTN not used)"]
    if facts["sw"]:
        r.append("sliding window")
    if facts["hd"] not in (64, 128):
        r.append(f"head size {facts['hd']}")
    if facts["gqa"] > 16:
        r.append(f"GQA {facts['gqa']}")
    if facts["sinks"]:
        r.append("attention sinks")
    if facts["hybrid"]:
        r.append("hybrid page (block enlarged to the mamba page)")
    if group == "bs64":
        r.append("block size 64")
    if group == "fp8skip0":
        r.append("padded KV blocks (skip layers), fixed by #75569 at the default block size")
    if group == "uq4":
        r.append("4-bit KV cache (HIP kernel reads fp16/bf16/fp8 KV only)")
    if group == "spec":
        r.append("multi-token verify queries (spec decode)")
    return r


def cells(mode):
    plan = PLAN_FULL if mode == "FULL" else PLAN_FAST
    mha = MHA_BACKENDS_FULL if mode == "FULL" else MHA_BACKENDS_FAST
    out = []
    for mk, groups in plan:
        hf, facts = MODELS[mk]
        in_len = min(16000, facts["maxpos"] - 512)
        max_len = min(facts["maxpos"], 20480)
        for g in groups:
            gargs, genv, glabel = GROUPS[g]
            for be in (MLA_BACKENDS if facts["mla"] else GROUP_BACKENDS.get(g) or (MHA_BACKENDS_FAST if facts.get("big") else mha)):
                args, env = list(gargs), dict(genv)
                if be == "aiter_env":
                    env["VLLM_ROCM_USE_AITER"] = "1"
                elif be != "auto":
                    args += ["--attention-backend", be]
                if be == "ROCM_AITER_MLA":
                    env["VLLM_ROCM_USE_AITER"] = "1"
                out.append({"id": f"{mk}.{g}.{be}", "model_key": mk, "model": hf, "group": f"{mk}.{g}",
                            "group_label": glabel, "backend": be, "args": args, "env": env,
                            "in_len": in_len, "max_len": max_len, "expected": expected_reasons(facts, g),
                            "gqa": facts["gqa"], "hd": facts["hd"]})
    return out


def launcher(c, port, out_dir, hf_home, prefix="49"):
    """Shell script text that serves one cell (exact quoting via shlex)."""
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in c["env"].items())
    cmd = ["vllm", "serve", c["model"], "--port", str(port), "--max-model-len", str(c["max_len"])] + c["args"]
    return (f"#!/usr/bin/env bash\nexport HF_HOME={shlex.quote(hf_home)}\n"
            f"exec env {env} {' '.join(shlex.quote(x) for x in cmd)} > {shlex.quote(out_dir)}/{prefix}_{c['id']}.server.log 2>&1\n")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        f, F = cells("FAST"), cells("FULL")
        assert len({c["id"] for c in F}) == len(F)
        assert all(c["in_len"] + 256 <= c["max_len"] for c in F), "context does not fit"
        s = launcher([c for c in F if c["group"] == "qwen3.spec"][0], 8001, "/x", "/hf")
        assert "'--speculative-config' '{\"method\": \"ngram\"" in s or "--speculative-config '{\"method\": \"ngram\"" in s, s
        assert [c for c in F if c["id"] == "phi2.base.auto"][0]["expected"] == ["head size 80"]
        print(f"selftest OK: FAST {len(f)} cells, FULL {len(F)} cells")
    elif sys.argv[1] == "launcher":
        c = json.loads(sys.argv[2])
        print(launcher(c, int(sys.argv[3]), sys.argv[4], sys.argv[5], *(sys.argv[6:7] or ["49"])), end="")
    else:
        for c in cells(sys.argv[1]):
            print(json.dumps(c))
