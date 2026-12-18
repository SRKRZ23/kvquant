#!/usr/bin/env bash
# 47 (~15-20 min, model cached by 43c): hybrid Qwen3-Next on ROCm. 43b saw fp8 KV decode at ~215 ms/token on ROCM_ATTN
# vs ~7.5 ms on ROCM_AITER_UNIFIED_ATTN (43c). Log said "Setting attention block size to 1088" + "Cannot use ROCm custom
# paged attention kernel, falling back to Triton". Same build, same request, 4 arms: which backend/dtype hits the fallback.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
exec > >(tee -a "$VZ_OUT/47_hybrid.log") 2>&1
M="$M_CODER"
for spec in "rattn_bf16|auto|ROCM_ATTN" "rattn_fp8|fp8|ROCM_ATTN" "aiter_bf16|auto|ROCM_AITER_UNIFIED_ATTN" "aiter_fp8|fp8|ROCM_AITER_UNIFIED_ATTN"; do
  IFS='|' read -r ARM DT BE <<< "$spec"
  echo "===== 47 $ARM kv=$DT backend=$BE $(date -u +%H:%M) ====="
  vz_stop
  if ! VZ_CTX=65536 vz_serve_try "47_$ARM" "$M" --kv-cache-dtype "$DT" --attention-backend "$BE"; then echo "[47] $ARM did not serve"; continue; fi
  grep -hoE "Cannot use ROCm custom paged attention[^.]*|Setting attention block size to [0-9]+|Using [A-Za-z_]+ ?[Bb]ackend[^.]*" "$VZ_OUT/47_$ARM.server.log" | sort | uniq -c
  vz_bench1 "47_${ARM}_warm" "$M" 2048 16 1 1 >/dev/null 2>&1
  vz_bench1 "47_${ARM}_32k" "$M" 32768 128 1 3 | grep -E "Mean TPOT|Mean TTFT|Output token throughput"
  grep -c "Cannot use ROCm custom paged attention" "$VZ_OUT/47_$ARM.server.log" | sed "s/^/[47] $ARM fallback warnings: /"
done
vz_stop
echo 47_DONE
