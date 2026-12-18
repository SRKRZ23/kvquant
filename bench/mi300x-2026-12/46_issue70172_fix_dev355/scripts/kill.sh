#!/usr/bin/env bash
# KILL-TEST 46 (~1 min, GPU-free): GSM8K data present, the nightly has --kv-cache-dtype-skip-layers, and the fix's
# target text is still in the installed chunked_prefill_paged_decode.py (patch dry run). If upstream already changed
# the gate, STOP: re-read main before spending GPU time.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/46_fallback.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_SHARED/gsm8k_test.jsonl"
[ -s "$D" ] || curl -sfL --max-time 120 -o "$D" https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
[ "$(wc -l < "$D" 2>/dev/null || echo 0)" -ge 1300 ] || { vz_verdict 46_rocm_fallback "kill: GSM8K download failed -> STOP"; exit 1; }
docker exec "$VZ_CONTAINER" bash -lc "vllm serve --help=all 2>&1 | grep -q -- '--kv-cache-dtype-skip-layers'" \
  || { vz_verdict 46_rocm_fallback "kill: no --kv-cache-dtype-skip-layers in this build -> STOP"; exit 1; }
docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 46_rocm_fallback/patch_fallback.py check" \
  || { vz_verdict 46_rocm_fallback "kill: decode gate text changed upstream (patch dry run failed) -> STOP, re-read main"; exit 1; }
vz_verdict 46_rocm_fallback "kill: data + flag + patch target OK -> GO"; exit 0
