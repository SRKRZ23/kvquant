#!/usr/bin/env bash
# Shared environment for the AMD MI300X droplet battery. Sourced by every run.sh / kill.sh.
# Everything here is laptop-independent: it runs on the droplet host or inside the nightly container.
set -u

# --- container / image ---
export VZ_IMG="${VZ_IMG:-vllm/vllm-openai-rocm:nightly}"
export VZ_CONTAINER="${VZ_CONTAINER:-amdbattery}"
export VZ_SHARED="${VZ_SHARED:-/shared-docker}"
# Session 3 (2026-12-11): ~300 GB of new models + 2 extra images. If orchestrate.sh bind-mounted the 5 TiB DO scratch
# NVMe at $VZ_SHARED/scratch, keep the HF cache there; otherwise the root disk (prefetch.sh then guards free space).
if [ -z "${HF_HOME:-}" ]; then
  if mountpoint -q "$VZ_SHARED/scratch" 2>/dev/null; then export HF_HOME="$VZ_SHARED/scratch/hf"; else export HF_HOME="$VZ_SHARED/hf"; fi
fi
export VZ_ROOT="${VZ_ROOT:-$VZ_SHARED/65-amd-droplet-battery}"   # this bundle, mounted into the container
export VZ_OUT="${VZ_OUT:-$VZ_ROOT/results}"

# --- models (VERIFIED to exist on HF, 2026-12-05; all fit on ONE MI300X 192GB) ---
# Lesson 2026-12-05: never hardcode a guessed model id. These were web-verified; preflight.sh smoke-loads
# each before any idea runs. FP8 repos are real pre-quantized checkpoints (load directly at fp8).
export M_SMALL="${M_SMALL:-Qwen/Qwen2.5-7B-Instruct}"             # verified, cached & benched OK on 0.35
export M_FALLBACK="${M_FALLBACK:-Qwen/Qwen2.5-14B-Instruct}"      # verified; used for the backend A/B (01)
export M_FP8="${M_FP8:-RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic}" # verified real FP8 repo (02)
export M_72B_FP8="${M_72B_FP8:-RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic}"  # public FP8 repo (neuralmagic-ent went 401 on 12-10)
export M_VL="${M_VL:-Qwen/Qwen2.5-VL-7B-Instruct}"               # verified; VL-under-concurrency repro (06)
# 07 + 08 (the two Dec 9 forum promises): the REPOMIND model. Verified on HF 2026-12-09: not gated, ~80 GB FP8,
# Qwen3NextForCausalLM, max_position_embeddings 262144, 48 layers / 12 full-attention (2 KV heads x 256).
export M_CODER="${M_CODER:-Qwen/Qwen3-Coder-Next-FP8}"
# 11 (day-0-style receipt): Qwen4-35B-A3B, released 2026-12-03, HF-verified not gated, Qwen4MoeForConditionalGeneration,
# 40 layers (10 full-attention, 2 KV heads x 256 -> ~20 KiB/token bf16), 1,048,576 ctx. BF16 113.6 GB, FP8 60.2 GB (OCP
# e4m3 -> vLLM converts to fnuz on gfx942). AMD published it on MI350X/MI355X only; no MI300X numbers anywhere (12-09).
export M_DAY0="${M_DAY0:-Qwen/Qwen4-35B-A3B}"
export M_DAY0_FP8="${M_DAY0_FP8:-Qwen/Qwen4-35B-A3B-FP8}"

# Which ideas run_all executes (space-separated 2-digit prefixes), IN THIS ORDER (most valuable first, so a cut-short
# session still closes the promises + the upstream PR receipt). 01-06 ran on 12-05. Example: VZ_IDEAS="01 02 03 04 05 06 07 08".
# 2026-12-11 SESSION 2 (12-10 session done: 13 08 09 07 10 ran). Public promises first: 14 = Kevin (#73233 rerun),
# T3a = #70172 10s arms + 07q goodput for Tim (Medium), 15 = Tibin (#65820 re-test), 16 = DiT profile in Diffusers
# (Wan2.1 1.3B + Qwen-Image; for AMD req 107677 "AI Framework & Diffusion Engineer"), then T3b = 11 Qwen4, 12 = InferSSD.
# 2026-12-11 SESSION 3 (session 2 never launched): the 3 open public promises first (14 Kevin, T3a Tim/#70172,
# 15 Tibin), then the 10 "AMD attention" ideas 17-26, cheapest/most-upstreamable first. 16 already ran on a free
# notebook; T3b (Qwen4 day-0) and 12 (InferSSD) are optional add-ons. See LAUNCH_SESSION3.md for presets.
# 2026-12-12: + 27 (our PR #70486 test on gfx942, ~10-25 min) right after 14.
# 2026-12-17 SESSION 7: open public promises first (32 Kevin #73233, 43 Tim rate sweep), 44 AIM check (reuses the
# Qwen3-Coder-Next weights 43 loaded), 31 #65820, then 30 and the
# researcher-path core (41 42 33 34 37). See LAUNCH_SESSION7.md.
# 2026-12-18 SESSION 8: 46 (candidate fix for vllm#70172) then 43c (Tim follow-ups; its 80 GB model downloads
# while 46 runs). See LAUNCH_SESSION8.md.
# 2026-12-18 SESSION 9: 48 (two public promises: forum t/11159 + #61433 block-size), 49 census (guard patch applied
# throughout), 52 fix kit on the census findings, 51 guard validation, 53 watch (two builds), 50 SGLang census last.
export VZ_IDEAS="${VZ_IDEAS:-48 49 52 51 53 50 54}"   # 54 agent load after 50 (reuses the SGLang image)

# --- serving knobs ---
export VZ_PORT="${VZ_PORT:-8001}"  # 8000 is taken by the AMD image's stock rocm (Jupyter) container
export VZ_CONC="${VZ_CONC:-1 8 32 64}"      # concurrency sweep
export VZ_CTX="${VZ_CTX:-32768}"
export VZ_NREQ="${VZ_NREQ:-120}"
# bench input/output lengths: MATCH the run that actually worked (smoke 2048/128). The 4096/256+--ignore-eos
# run returned 3.31 tok/s / "all requests failed" -> do NOT use --ignore-eos, keep lengths modest.
export VZ_RIN="${VZ_RIN:-2048}"
export VZ_ROUT="${VZ_ROUT:-128}"
# prefix caching flag for vz_serve (vz_serve_try retries without it if a hybrid model refuses it)
export VZ_PREFIX="${VZ_PREFIX---enable-prefix-caching}"

# ROCm AITER backend selection on vLLM 0.35 is via FEATURE-FLAG env vars (NOT the removed
# VLLM_ATTENTION_BACKEND). Observed valid: VLLM_ROCM_USE_AITER, VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION.
export AITER_ENV="${AITER_ENV:-VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1}"

mkdir -p "$VZ_OUT" 2>/dev/null || true

# Log a kill-test verdict line that run_all greps at the end.
vz_verdict() { echo "VZ_VERDICT [$1] $2"; }
# Guard a long step with an ETA print (his "state ETA before long runs" rule).
vz_eta() { echo "VZ_ETA [$1] approx ${2}"; }
