#!/usr/bin/env bash
# 43c (~60-70 min, VZ_43C_EXTRA=0 -> ~45-55 min; + Qwen3-Coder-Next-FP8 download ~10-15 min): Tim Urista's two follow-ups to the 43b sweep, same
# client, same seed-133 CRN schedule, same 128K prompts and deadline (TTFT <= 30 s, mean TPOT <= 100 ms).
#  1) Prefill chunk size at 4 req/min (bf16, AITER unified attention). 43b finding: a request misses EXACTLY when the
#     next 128K prompt arrives before it would finish alone (~10.8 s; 60/60 requests). The victim gets one token per
#     scheduler step and each step carries one prefill chunk, so its stall ~= min(tokens left, chunks) x chunk time.
#     PREDICTION written before the run: 16K and ~4.6K chunks -> stall ~= the whole ~10 s prefill -> still 6/10;
#     ~1.2K chunks (more chunks than the 64 answer tokens) -> the victim finishes during the prefill -> more on time,
#     at the cost of a longer TTFT for the new prompt. Chunk sizes are multiples of the 576-token attention block this
#     hybrid model gets with bf16 KV (43b log), in case the scheduler needs that.
#  2) fp8 KV on ROCM_AITER_UNIFIED_ATTN at 1 / 2 / 4 req/min (43b fp8 ran on ROCM_ATTN at ~215 ms/token).
# Output: 43c_summary.md (43b summary format) + 43c_pauses.md (per-miss breakdown + the miss rule). NOT posted.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/43c_tim.log"; exec > >(tee -a "$V") 2>&1
vz_eta "43c run" "~60-70 min (4 server configs, 6 sweep cells + 3 extra cells at 128K)"
CTX="${VZ_43_CTX:-131072}"; N="${VZ_43_N:-10}"; SEED="${VZ_43_SEED:-133}"
WIN="$VZ_OUT/43c_windows.tsv"; : > "$WIN"
cts() { docker exec "$VZ_CONTAINER" date +'%m-%d %H:%M:%S'; }
AITER="--attention-backend ROCM_AITER_UNIFIED_ATTN"
# name | kv dtype | extra args | gaps (s)
ARMS=(
  "aiter_bdefault|auto|$AITER|15"
  "aiter_b4608|auto|$AITER --max-num-batched-tokens 4608|15"
  "aiter_b1152|auto|$AITER --max-num-batched-tokens 1152|15"
  "fp8_aiter|fp8|$AITER|60 30 15"
)
[ -n "${VZ_43C_ARMS:-}" ] && { SEL=" $VZ_43C_ARMS "; } || SEL=""
for spec in "${ARMS[@]}"; do
  IFS='|' read -r ARM DT EXTRA GAPS <<< "$spec"
  [ -n "$SEL" ] && case "$SEL" in *" $ARM "*) ;; *) continue ;; esac
  echo; echo "[43c] ===== arm=$ARM kv=$DT ($EXTRA) gaps=$GAPS $(date -u +%H:%M) ====="
  vz_stop
  if ! VZ_CTX=262144 vz_serve_try "43c_${ARM}" "$M_CODER" --kv-cache-dtype "$DT" $EXTRA; then
    echo "[43c] $ARM did not serve (see 43c_${ARM}.server.log)"; vz_stop; continue
  fi
  grep -m1 "non-default args" "$VZ_OUT/43c_${ARM}.server.log" > "$VZ_OUT/43c_${ARM}.effective.txt" 2>/dev/null
  grep -hoE "Overriding with [A-Z_]+|Using [A-Za-z_]+ ?[Bb]ackend[^.]*|Cannot use ROCm custom paged attention|max_num_batched_tokens=[0-9]+|Chunked prefill is enabled with max_num_batched_tokens=[0-9]+|Setting attention block size to [0-9]+" \
    "$VZ_OUT/43c_${ARM}.server.log" 2>/dev/null | sort | uniq -c >> "$VZ_OUT/43c_${ARM}.effective.txt"
  cat "$VZ_OUT/43c_${ARM}.effective.txt"
  docker exec "$VZ_CONTAINER" bash -lc \
    "timeout 900 vllm bench serve --model '$M_CODER' --host 127.0.0.1 --port $VZ_PORT --dataset-name random \
       --random-input-len 8192 --random-output-len 64 --max-concurrency 1 --num-prompts 2 >/dev/null 2>&1" \
    || echo "[43c] warm-up failed $ARM"
  for GAP in $GAPS; do
    vz_metrics "43c_${ARM}_g${GAP}_before"
    T0=$(cts)
    echo "[43c] goodq $ARM ctx=$CTX gap=${GAP}s n=$N seed=$SEED $(date -u +%H:%M)"
    VZ_PY_TIMEOUT=3000 vz_py "43b_rate_sweep_crn/goodq_crn.py" --tag "c${ARM}-g${GAP}-" --ctx "$CTX" --n "$N" --mean-gap "$GAP" --seed "$SEED" \
      --req-timeout 600 --label "$ARM" --out "$VZ_OUT/43c_${ARM}_g${GAP}.json" || echo "[43c] goodq FAIL $ARM $GAP"
    T1=$(cts)
    vz_metrics "43c_${ARM}_g${GAP}_after"
    printf '%s\t%s\t%s\t%s\n' "$ARM" "$GAP" "$T0" "$T1" >> "$WIN"
  done
  # extra cells on the same server (no restart), default arm only. Article caveats from 43b:
  #  sNNN = same 4 req/min, other arrival seeds -> is 6/10 typical? (Poisson estimate P(miss)=1-exp(-rate x 10.4 s)=0.50)
  #  o512 = 512-token answers (min_tokens=max_tokens=512, same prompts): the ~10 s stall spreads over 8x more tokens.
  #  PREDICTION before the run: o512 -> more requests overlap a prefill (longer decode window) but mean TPOT stays
  #  under 100 ms, so most are "on time" while the per-request longest pause is still ~0.5-2.5 s.
  if [ "$ARM" = aiter_bdefault ] && [ "${VZ_43C_EXTRA:-1}" = 1 ]; then
    for cell in "s134|15|--seed 134" "s135|15|--seed 135" "o512|15|--seed $SEED --min-tokens 512 --max-tokens 512"; do
      IFS='|' read -r SUF GAP CARGS <<< "$cell"; CA="${ARM}-${SUF}"
      ln -sf "43c_${ARM}.server.log" "$VZ_OUT/43c_${CA}.server.log"
      vz_metrics "43c_${CA}_g${GAP}_before"; T0=$(cts)
      echo "[43c] goodq $CA ctx=$CTX gap=${GAP}s n=$N $CARGS $(date -u +%H:%M)"
      VZ_PY_TIMEOUT=3000 vz_py "43b_rate_sweep_crn/goodq_crn.py" --tag "c${CA}-g${GAP}-" --ctx "$CTX" --n "$N" --mean-gap "$GAP" $CARGS \
        --req-timeout 600 --label "$CA" --out "$VZ_OUT/43c_${CA}_g${GAP}.json" || echo "[43c] goodq FAIL $CA"
      T1=$(cts); vz_metrics "43c_${CA}_g${GAP}_after"
      printf '%s\t%s\t%s\t%s\n' "$CA" "$GAP" "$T0" "$T1" >> "$WIN"
    done
  fi
  vz_stop
done
vz_pyc "43b_rate_sweep_crn/summarize_43b.py" --out-dir "$VZ_OUT" --prefix 43c > "$VZ_OUT/43c_summary.md" 2>&1 || echo "[43c] summary FAILED"
python3 "$HERE/43b_rate_sweep_crn/pauses_43b.py" "$VZ_OUT" 43c > "$VZ_OUT/43c_pauses.md" 2>&1 || echo "[43c] pauses FAILED"
cat "$VZ_OUT/43c_summary.md" "$VZ_OUT/43c_pauses.md"
vz_verdict 43c_tim_followup "run: $(grep -m1 '^VERDICT' "$VZ_OUT/43c_summary.md" | cut -c1-300)"
exit 0
