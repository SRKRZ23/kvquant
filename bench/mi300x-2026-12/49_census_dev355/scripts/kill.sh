#!/usr/bin/env bash
# KILL-TEST 49 (~2 min, GPU-free): GSM8K data, cell matrix self-test, and which census models exist + are not gated
# on HF (inside the container, no download). STOP if fewer than 3 models are usable.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/49_census.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_SHARED/gsm8k_test.jsonl"
[ -s "$D" ] || curl -sfL --max-time 120 -o "$D" https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
[ "$(wc -l < "$D" 2>/dev/null || echo 0)" -ge 1300 ] || { vz_verdict 49_census "kill: GSM8K download failed -> STOP"; exit 1; }
python3 "$HERE/49_census/cells.py" selftest || { vz_verdict 49_census "kill: cells.py selftest failed -> STOP"; exit 1; }
MODELS=$(python3 "$HERE/49_census/cells.py" "${VZ49_MODE:-FULL}" | python3 -c "import sys,json;print(' '.join(sorted({json.loads(l)['model'] for l in sys.stdin})))")
: > "$VZ_OUT/49_models_ok.txt"
for m in $MODELS; do
  if docker exec "$VZ_CONTAINER" bash -lc "python3 -c \"from huggingface_hub import HfApi; i=HfApi().model_info('$m'); import sys; sys.exit(1 if i.gated else 0)\"" >/dev/null 2>&1; then
    echo "$m" >> "$VZ_OUT/49_models_ok.txt"; echo "[49] model OK: $m"
  else echo "[49] model MISSING or GATED (its cells are skipped): $m"; fi
done
# the 70B (72.7 GB) only if it is already (being) cached or the HF disk has room for it
M70=amd/Llama-3.3-70B-Instruct-FP8-KV
if grep -qx "$M70" "$VZ_OUT/49_models_ok.txt"; then
  free=$(df -BG --output=avail "$HF_HOME" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ ! -d "$HF_HOME/hub/models--amd--Llama-3.3-70B-Instruct-FP8-KV" ] && [ "${free:-0}" -lt 90 ]; then
    sed -i "\|^$M70\$|d" "$VZ_OUT/49_models_ok.txt"; echo "[49] 70B skipped: only ${free:-?} GB free on the HF disk"
  fi
fi
# energy per token: needs a readable GPU power source on the host (sysfs hwmon, amd-smi or rocm-smi)
python3 "$HERE/common/power.py" probe | tee "$VZ_OUT/49_power_probe.txt" || echo "[49] no GPU power source: J/token columns stay empty"
n=$(wc -l < "$VZ_OUT/49_models_ok.txt")
[ "$n" -ge 3 ] || { vz_verdict 49_census "kill: only $n census models usable -> STOP"; exit 1; }
vz_verdict 49_census "kill: $n models usable, mode ${VZ49_MODE:-FULL} -> GO"; exit 0
