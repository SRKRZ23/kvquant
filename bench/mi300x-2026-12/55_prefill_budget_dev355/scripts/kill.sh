#!/usr/bin/env bash
# KILL-TEST 55 (~1 min, GPU-free): 43b client + summaries present, nightly takes the prefill-budget flags, model cached.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/55_prefill.log"; exec > >(tee -a "$V") 2>&1
for f in goodq_crn.py summarize_43b.py pauses_43b.py; do
  [ -f "$HERE/43b_rate_sweep_crn/$f" ] || { vz_verdict 55_prefill_budget "kill: 43b $f missing -> STOP"; exit 1; }
done
H=$(docker exec "$VZ_CONTAINER" bash -lc "vllm serve --help=all 2>&1")
for f in --attention-backend --max-num-batched-tokens --kv-cache-dtype --long-prefill-token-threshold; do
  echo "$H" | grep -q -- "$f" || { vz_verdict 55_prefill_budget "kill: no $f in this build -> STOP"; exit 1; }
done
ASYNC=1; echo "$H" | grep -q -- "--async-scheduling" || { echo "[55] no --async-scheduling: async arms skipped"; ASYNC=0; }
echo "export VZ55_ASYNC=$ASYNC" > "$VZ_OUT/55.env"
vz_verdict 55_prefill_budget "kill: client + flags OK (async=$ASYNC) -> GO"; exit 0
