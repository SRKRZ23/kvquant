#!/usr/bin/env bash
# KILL-TEST 43c (~1 min, GPU-free): the 43b client + summary are present and the nightly takes the flags.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/43c_tim.log"; exec > >(tee -a "$V") 2>&1
[ -f "$HERE/43b_rate_sweep_crn/goodq_crn.py" ] || { vz_verdict 43c_tim_followup "kill: 43b client missing -> STOP"; exit 1; }
H=$(docker exec "$VZ_CONTAINER" bash -lc "vllm serve --help=all 2>&1")
for f in --attention-backend --max-num-batched-tokens --kv-cache-dtype; do
  echo "$H" | grep -q -- "$f" || { vz_verdict 43c_tim_followup "kill: no $f in this build -> STOP"; exit 1; }
done
vz_verdict 43c_tim_followup "kill: client + flags OK -> GO"; exit 0
