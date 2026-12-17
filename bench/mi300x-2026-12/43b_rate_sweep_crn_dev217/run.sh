#!/usr/bin/env bash
# 43b (~60 min): re-run of idea 43 with COMMON RANDOM NUMBERS. 43 used a different seed per rate with n=8, and the
# realized mean gaps came out 34.6 / 27.1 / 26.8 s for nominal 15 / 30 / 60 s (seed 44 was a >p99 outlier), so the
# three "rates" were really one load. Here: ONE seed (133, unit schedule span 9.06 for 10 questions = typical), every
# rate replays the same unit schedule scaled exactly by the mean gap; --tag makes each rate's request line unique so the
# prefix cache cannot reuse an earlier rate. Same arms, deadline, client logic as 43. Launched after ALL_DONE.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/43b_rate_sweep.log"; exec > >(tee -a "$V") 2>&1
vz_eta "43b run" "~60 min (3 KV formats x 3 arrival rates at 128K, CRN schedule)"
CTX="${VZ_43_CTX:-131072}"; N="${VZ_43_N:-10}"; SEED="${VZ_43_SEED:-133}"; GAPS="${VZ_43_GAPS:-15 30 60}"
WIN="$VZ_OUT/43b_windows.tsv"; : > "$WIN"
cts() { docker exec "$VZ_CONTAINER" date +'%m-%d %H:%M:%S'; }   # container clock = the clock vLLM logs with
for ARM in ${VZ_43_ARMS:-auto_aiter fp8 turboquant_4bit_nc}; do
  echo; echo "[43b] ===== arm=$ARM $(date -u +%H:%M) ====="
  vz_stop
  if [ "$ARM" = auto_aiter ]; then DT=auto; EXTRA="--attention-backend ROCM_AITER_UNIFIED_ATTN"; else DT=$ARM; EXTRA=""; fi
  if ! VZ_CTX=262144 vz_serve_try "43b_${ARM}" "$M_CODER" --kv-cache-dtype "$DT" $EXTRA; then
    echo "[43b] $ARM did not serve"; vz_stop; continue
  fi
  grep -m1 "non-default args" "$VZ_OUT/43b_${ARM}.server.log" > "$VZ_OUT/43b_${ARM}.effective.txt" 2>/dev/null
  grep -hoE "Overriding with [A-Z_]+|Using [A-Za-z_]+ ?[Bb]ackend[^.]*|Cannot use ROCm custom paged attention" \
    "$VZ_OUT/43b_${ARM}.server.log" 2>/dev/null | sort | uniq -c >> "$VZ_OUT/43b_${ARM}.effective.txt"
  docker exec "$VZ_CONTAINER" bash -lc \
    "timeout 900 vllm bench serve --model '$M_CODER' --host 127.0.0.1 --port $VZ_PORT --dataset-name random \
       --random-input-len 8192 --random-output-len 64 --max-concurrency 1 --num-prompts 2 >/dev/null 2>&1" \
    || echo "[43b] warm-up failed $ARM"
  for GAP in $GAPS; do
    vz_metrics "43b_${ARM}_g${GAP}_before"
    T0=$(cts)
    echo "[43b] goodq $ARM ctx=$CTX gap=${GAP}s n=$N seed=$SEED $(date -u +%H:%M)"
    VZ_PY_TIMEOUT=3000 vz_py "43b_rate_sweep_crn/goodq_crn.py" --tag "g${GAP}-" --ctx "$CTX" --n "$N" --mean-gap "$GAP" --seed "$SEED" \
      --req-timeout 600 --label "$ARM" --out "$VZ_OUT/43b_${ARM}_g${GAP}.json" || echo "[43b] goodq FAIL $ARM $GAP"
    T1=$(cts)
    vz_metrics "43b_${ARM}_g${GAP}_after"
    printf '%s\t%s\t%s\t%s\n' "$ARM" "$GAP" "$T0" "$T1" >> "$WIN"
  done
  vz_stop
done
vz_pyc "43b_rate_sweep_crn/summarize_43b.py" --out-dir "$VZ_OUT" > "$VZ_OUT/43b_summary.md" 2>&1 || echo "[43b] summary FAILED"
cat "$VZ_OUT/43b_summary.md"
vz_verdict 43b_rate_sweep_crn "run: $(grep -m1 '^VERDICT' "$VZ_OUT/43b_summary.md" | cut -c1-300)"
exit 0
