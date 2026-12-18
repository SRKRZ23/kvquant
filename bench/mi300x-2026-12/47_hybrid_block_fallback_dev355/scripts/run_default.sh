#!/usr/bin/env bash
# 47b: same request, NO --attention-backend flag: which backend does this build pick for Qwen3-Next, and is it slow.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
exec > >(tee -a "$VZ_OUT/47_hybrid.log") 2>&1
M="$M_CODER"
for spec in "default_bf16|auto" "default_fp8|fp8"; do
  IFS='|' read -r ARM DT <<< "$spec"
  echo "===== 47 $ARM kv=$DT backend=(default) $(date -u +%H:%M) ====="
  vz_stop
  if ! VZ_CTX=65536 vz_serve_try "47_$ARM" "$M" --kv-cache-dtype "$DT"; then echo "[47] $ARM did not serve"; continue; fi
  grep -hoE "Cannot use ROCm custom paged attention[^.]*|Setting attention block size to [0-9]+|Using [A-Za-z_]+ ?[Bb]ackend[^.]*|[A-Z_]*ATTN[A-Z_]* backend[^.]*|attention backend[^.]*" "$VZ_OUT/47_$ARM.server.log" | sort | uniq -c | head -8
  vz_bench1 "47_${ARM}_warm" "$M" 2048 16 1 1 >/dev/null 2>&1
  vz_bench1 "47_${ARM}_32k" "$M" 32768 128 1 3 | grep -E "Mean TPOT|Mean TTFT|Output token throughput"
  grep -c "Cannot use ROCm custom paged attention" "$VZ_OUT/47_$ARM.server.log" | sed "s/^/[47] $ARM fallback warnings: /"
done
vz_stop
echo 47B_DONE
