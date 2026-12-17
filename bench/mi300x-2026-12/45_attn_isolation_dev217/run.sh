#!/usr/bin/env bash
# 45 (~40-50 min): Hakob's question on t/11131 (12-17). The 12-10 "AITER" arm (233.6 -> 7.3 ms/token at 128K) also set
# VLLM_ROCM_USE_AITER=1, which moved the FP8 linears and MoE experts to AITER kernels, so the gap was not attention alone.
# Same session, same model/build/client, 128K random input, 256 output, c1 x 2 prompts after a warm-up. Four arms:
#   default        ROCM_ATTN (576-token block -> Triton fallback) + Triton FP8 linear/MoE
#   triton_attn    --attention-backend TRITON_ATTN + Triton FP8 linear/MoE          (Hakob's suggested run)
#   aiter_attn     --attention-backend ROCM_AITER_UNIFIED_ATTN + Triton FP8 linear/MoE  (attention only)
#   aiter_all      VLLM_ROCM_USE_AITER=1 + ROCM_AITER_UNIFIED_ATTN (AITER attention + AITER linear/MoE, = 12-10 arm)
# Each arm is labelled by the layer table vLLM prints (attention / linear / moe kernels), not by the flags we meant.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/45_attn_isolation.log"; exec > >(tee -a "$V") 2>&1
vz_eta "45 run" "~40-50 min (4 arms x 128K c1)"
C=131072
ARMS="default||
triton_attn||--attention-backend TRITON_ATTN
aiter_attn||--attention-backend ROCM_AITER_UNIFIED_ATTN
aiter_all|VLLM_ROCM_USE_AITER=1|--attention-backend ROCM_AITER_UNIFIED_ATTN"
while IFS='|' read -r ARM ENV ARGS; do
  [ -z "$ARM" ] && continue
  echo; echo "[45] ===== arm=$ARM env='$ENV' args='$ARGS' $(date -u +%H:%M) ====="
  vz_stop
  if ! VZ_SERVE_ENV="$ENV" VZ_CTX=262144 vz_serve_try "45_$ARM" "$M_CODER" $ARGS; then
    echo "[45] $ARM did not serve"; vz_stop; continue
  fi
  L="$VZ_OUT/45_$ARM.server.log"
  { grep -m1 "non-default args" "$L" | cut -c1-400
    grep -E "(attention|linear|moe) +\| +[0-9]+ \|" "$L" | sed 's/.*utils.py:[0-9]*\] *//' | cut -c1-150
    grep -m3 -iE "Falling back|Triton implementation|block size to [0-9]+" "$L" | cut -c1-200; } > "$VZ_OUT/45_$ARM.effective.txt"
  cat "$VZ_OUT/45_$ARM.effective.txt"
  docker exec "$VZ_CONTAINER" bash -lc "timeout 900 vllm bench serve --model '$M_CODER' --host 127.0.0.1 --port $VZ_PORT \
     --dataset-name random --random-input-len 8192 --random-output-len 64 --max-concurrency 1 --num-prompts 2 >/dev/null 2>&1" \
     || echo "[45] warm-up failed $ARM"
  docker exec "$VZ_CONTAINER" bash -lc "timeout 2400 vllm bench serve --model '$M_CODER' --host 127.0.0.1 --port $VZ_PORT \
     --dataset-name random --random-input-len $((C - 2048)) --random-output-len 256 --max-concurrency 1 --num-prompts 2 \
     --save-result --result-dir $VZ_OUT --result-filename 45_${ARM}_c1.json" || echo "[45] bench FAIL $ARM"
  vz_stop
done <<< "$ARMS"
{ echo "# 45 attention isolation, Qwen3-Coder-Next-FP8, 128K input, 256 output, c1 x 2, one MI300X, same build"
  echo; echo "| arm | self-attn backend | linear | moe | TTFT s | ms/token | ITL p99 ms |"; echo "|---|---|---|---|---|---|---|"
  for ARM in default triton_attn aiter_attn aiter_all; do
    E="$VZ_OUT/45_$ARM.effective.txt"
    at=$(grep -m1 "self_attn" "$E" 2>/dev/null | awk -F'|' '{gsub(/ /,"",$3); print $3}')
    li=$(grep -m1 -E "^linear.*(Fp8|fp8)" "$E" 2>/dev/null | awk -F'|' '{gsub(/ /,"",$3); print $3}')
    mo=$(grep -m1 "^moe" "$E" 2>/dev/null | awk -F'|' '{print $3}' | awk '{print $1}')
    python3 - "$VZ_OUT/45_${ARM}_c1.json" "$ARM" "$at" "$li" "$mo" <<'PY'
import json, sys
f, arm, at, li, mo = sys.argv[1:6]
try:
    d = json.load(open(f)); ok = d.get("completed", 0)
    print(f"| {arm} | {at or '?'} | {li or '?'} | {mo or '?'} | {d['median_ttft_ms']/1000:.1f} | {d['median_tpot_ms']:.1f} | {d.get('p99_itl_ms', 0):.1f} |" if ok else f"| {arm} | {at} | {li} | {mo} | failed | failed | - |")
except Exception as e:
    print(f"| {arm} | {at or '?'} | {li or '?'} | {mo or '?'} | no result | no result | - |")
PY
  done; } > "$VZ_OUT/45_summary.md"
cat "$VZ_OUT/45_summary.md"
vz_verdict 45_attn_isolation "run: $(grep '^| ' "$VZ_OUT/45_summary.md" | tail -4 | awk -F'|' '{printf "%s %s ms/tok; ", $2, $7}')"
exit 0
