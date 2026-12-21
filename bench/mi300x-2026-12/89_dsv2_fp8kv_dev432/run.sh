#!/usr/bin/env bash
# RUN 89 (~25-30 min): the open forum promise from 2026-12-20 (t/11163): idea 70 saw DeepSeek-V2-Lite-Chat fp8 KV GSM8K
# 0.684 vs 0.726 bf16 KV (-4.2 pp, ONE run of 500 questions, auto = TRITON_MLA). Rerun before anything is filed:
#   4 cells, each served once (max-model-len 20480, as 70): base/fp8 KV x TRITON_MLA (auto) / ROCM_AITER_MLA (AITER=1),
#   GSM8K full test (1,319), greedy, 3 runs per cell (run-to-run spread = serving nondeterminism at conc 128),
#   paired bootstrap CI fp8 - base per backend on the per-question mean over the 3 runs.
# FAST variant: VZ89_RUNS=1 VZ89_CELLS="base_triton fp8_triton" (~10 min).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/89_dsv2_fp8kv.log"; exec > >(tee -a "$V") 2>&1
vz_eta "89 DSv2-Lite fp8 KV rerun" "~25-30 min (4 serves x 3 GSM8K 1319 runs)"
M="deepseek-ai/DeepSeek-V2-Lite-Chat"; D="$VZ_SHARED/gsm8k_test.jsonl"; RUNS="${VZ89_RUNS:-3}"
cell() { case "$1" in
  base_triton) echo "|" ;;
  fp8_triton) echo "|--kv-cache-dtype fp8" ;;
  base_aiter) echo "VLLM_ROCM_USE_AITER=1|--attention-backend ROCM_AITER_MLA" ;;
  fp8_aiter) echo "VLLM_ROCM_USE_AITER=1|--kv-cache-dtype fp8 --attention-backend ROCM_AITER_MLA" ;;
esac; }
for C in ${VZ89_CELLS:-base_triton fp8_triton base_aiter fp8_aiter}; do
  SPEC=$(cell "$C"); ENVS="${SPEC%%|*}"; ARGS="${SPEC#*|}"
  echo "===== 89 $C: env '$ENVS' args '$ARGS' $(date -u +%H:%M)"
  vz_stop
  if ! VZ_SERVE_ENV="$ENVS" VZ_CTX=20480 VZ_PREFIX="" VZ_HEALTH_S=1200 vz_serve_try "89_$C" "$M" $ARGS; then
    echo "[89] $C did not serve: $(grep -hE 'Error|raise' "$VZ_OUT/89_$C.server.log" | grep -v libtinfo | tail -1 | cut -c1-200)"; continue
  fi
  grep -hoE "for [A-Z_, ]+ backend\(s\)|Using [A-Za-z_]+ (attention )?backend|AttentionBackendEnum\.[A-Z_]+" "$VZ_OUT/89_$C.server.log" | sort | uniq -c | head -3 > "$VZ_OUT/89_$C.backend"
  grep -hiE "kv.cache.dtype|k_scale|v_scale|fp8" "$VZ_OUT/89_$C.server.log" | grep -viE "libtinfo" | cut -c1-220 | head -8 > "$VZ_OUT/89_$C.kvlines.txt"
  cat "$VZ_OUT/89_$C.backend"
  for r in $(seq 1 "$RUNS"); do
    VZ_PY_TIMEOUT=900 vz_py 24_quant_regress/gsm24.py --model "$M" --arm "${C}_r$r" --data "$D" \
      --out "$VZ_OUT/89_${C}_r$r.json" --n 1319 --conc 128 | grep RESULT
  done
done
vz_stop
python3 "$HERE/89_dsv2_fp8kv_rerun/summarize_89.py" "$VZ_OUT" | tee "$VZ_OUT/89_summary.md"
vz_verdict 89_dsv2_fp8kv_rerun "run: $(grep -m1 '^VERDICT' "$VZ_OUT/89_summary.md" || echo 'see 89_summary.md')"
exit 0
