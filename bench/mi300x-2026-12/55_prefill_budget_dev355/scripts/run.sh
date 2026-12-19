#!/usr/bin/env bash
# 55 (~55-65 min, model already cached): the "separate prefill budget" run promised to Tim Urista (Medium, 12-17/12-18).
# Same client, same seed-133 CRN schedule, same 128K prompts and deadline as 43c (TTFT <= 30 s, mean TPOT <= 100 ms),
# Qwen3-Coder-Next-FP8, ROCM_AITER_UNIFIED_ATTN, 4 req/min (15 s mean gap), n = 10.
# 43c reference (older nightly): default 16K chunks 6/10 on time; 4608 chunks 6/10; 1152 chunks 0/10 (each chunk step
# ~125 ms, so decodes crawl); fp8 KV 8/10.
# Arms:
#   bdefault        control on this nightly (does 6/10 reproduce?)
#   lpt4608/lpt2304 --long-prefill-token-threshold: caps how many prefill tokens ONE long request takes per step while
#                   the step budget stays 16K (a per-request prefill budget, separate from the step budget)
#   b2304           plain 2304-token chunks (between the 43c 4608 and 1152 points)
#   async_bdefault  --async-scheduling (overlaps CPU scheduling with the GPU step: cuts per-step overhead)
#   async_b2304     async + 2304 chunks: if per-step overhead is what made small chunks slow, this is where it shows
#   fp8_lpt4608     fp8 KV (43c best, 8/10) + the per-request budget
# PREDICTION written before the run: with one long prefill in flight at a time (43c max waiting 1), a per-request
# threshold behaves like a chunk of that size, so lpt4608 ~= 43c b4608 (about 6/10) and lpt2304 lands between 6/10 and
# 0/10. Async scheduling helps only if the 125 ms chunk step is mostly CPU overhead: async_b2304 >= b2304 + 2 would say yes.
# Output: 55_summary.md (43b format) + 55_pauses.md. NOT posted.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/55_prefill.log"; exec > >(tee -a "$V") 2>&1
source "$VZ_OUT/55.env" 2>/dev/null || VZ55_ASYNC=0
vz_eta "55 run" "~55-65 min (7 server configs x 10 requests at 128K, 15 s gaps)"
CTX="${VZ_43_CTX:-131072}"; N="${VZ_43_N:-10}"; SEED="${VZ_43_SEED:-133}"; GAP=15
WIN="$VZ_OUT/55_windows.tsv"; : > "$WIN"
cts() { docker exec "$VZ_CONTAINER" date +'%m-%d %H:%M:%S'; }
AITER="--attention-backend ROCM_AITER_UNIFIED_ATTN"
# name | kv dtype | extra args | needs async
ARMS=(
  "bdefault|auto|$AITER|0"
  "lpt4608|auto|$AITER --long-prefill-token-threshold 4608|0"
  "lpt2304|auto|$AITER --long-prefill-token-threshold 2304|0"
  "b2304|auto|$AITER --max-num-batched-tokens 2304|0"
  "async_bdefault|auto|$AITER --async-scheduling|1"
  "async_b2304|auto|$AITER --async-scheduling --max-num-batched-tokens 2304|1"
  "fp8_lpt4608|fp8|$AITER --long-prefill-token-threshold 4608|0"
)
[ -n "${VZ55_ARMS:-}" ] && SEL=" $VZ55_ARMS " || SEL=""
for spec in "${ARMS[@]}"; do
  IFS='|' read -r ARM DT EXTRA NA <<< "$spec"
  [ -n "$SEL" ] && case "$SEL" in *" $ARM "*) ;; *) continue ;; esac
  [ "$NA" = 1 ] && [ "$VZ55_ASYNC" != 1 ] && { echo "[55] $ARM skipped (no async flag)"; continue; }
  echo; echo "[55] ===== arm=$ARM kv=$DT ($EXTRA) $(date -u +%H:%M) ====="
  vz_stop
  if ! VZ_CTX=262144 vz_serve_try "55_${ARM}" "$M_CODER" --kv-cache-dtype "$DT" $EXTRA; then
    echo "[55] $ARM did not serve (see 55_${ARM}.server.log)"; tail -3 "$VZ_OUT/55_${ARM}.server.log" | cut -c1-300; vz_stop; continue
  fi
  grep -m1 "non-default args" "$VZ_OUT/55_${ARM}.server.log" > "$VZ_OUT/55_${ARM}.effective.txt" 2>/dev/null
  grep -hoE "Overriding with [A-Z_]+|Using [A-Za-z_]+ ?[Bb]ackend[^.]*|max_num_batched_tokens=[0-9]+|long_prefill_token_threshold=[0-9]+|async_scheduling=[A-Za-z]+|Asynchronous scheduling is enabled[^.]*|Setting attention block size to [0-9]+" \
    "$VZ_OUT/55_${ARM}.server.log" 2>/dev/null | sort | uniq -c >> "$VZ_OUT/55_${ARM}.effective.txt"
  cat "$VZ_OUT/55_${ARM}.effective.txt"
  docker exec "$VZ_CONTAINER" bash -lc \
    "timeout 900 vllm bench serve --model '$M_CODER' --host 127.0.0.1 --port $VZ_PORT --dataset-name random \
       --random-input-len 8192 --random-output-len 64 --max-concurrency 1 --num-prompts 2 >/dev/null 2>&1" \
    || echo "[55] warm-up failed $ARM"
  vz_metrics "55_${ARM}_g${GAP}_before"; T0=$(cts)
  echo "[55] goodq $ARM ctx=$CTX gap=${GAP}s n=$N seed=$SEED $(date -u +%H:%M)"
  VZ_PY_TIMEOUT=3000 vz_py "43b_rate_sweep_crn/goodq_crn.py" --tag "p${ARM}-g${GAP}-" --ctx "$CTX" --n "$N" --mean-gap "$GAP" --seed "$SEED" \
    --req-timeout 600 --label "$ARM" --out "$VZ_OUT/55_${ARM}_g${GAP}.json" || echo "[55] goodq FAIL $ARM"
  T1=$(cts); vz_metrics "55_${ARM}_g${GAP}_after"
  printf '%s\t%s\t%s\t%s\n' "$ARM" "$GAP" "$T0" "$T1" >> "$WIN"
  vz_stop
done
vz_pyc "43b_rate_sweep_crn/summarize_43b.py" --out-dir "$VZ_OUT" --prefix 55 > "$VZ_OUT/55_summary.md" 2>&1 || echo "[55] summary FAILED"
python3 "$HERE/43b_rate_sweep_crn/pauses_43b.py" "$VZ_OUT" 55 > "$VZ_OUT/55_pauses.md" 2>&1 || echo "[55] pauses FAILED"
cat "$VZ_OUT/55_summary.md" "$VZ_OUT/55_pauses.md"
vz_verdict 55_prefill_budget "run: $(grep -m1 '^VERDICT' "$VZ_OUT/55_summary.md" | cut -c1-300)"
exit 0
