#!/usr/bin/env bash
# 12-18 rerun of the 3 probes only (profiler prompt was 4097 > 4096 tokens), then the summary. Old probe files kept as *.run1.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
exec > >(tee -a "$VZ_OUT/46_reprobe.log") 2>&1
M="$M_SMALL"; P="46_rocm_fallback/patch_fallback.py"
patchctl() { docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 $P $1"; }
trap 'patchctl revert' EXIT
for a in stock_skip0 patched_skip0 stock_fp8; do for e in json log; do
  [ -f "$VZ_OUT/46_probe_$a.$e" ] && [ ! -f "$VZ_OUT/46_probe_$a.run1.$e" ] && cp "$VZ_OUT/46_probe_$a.$e" "$VZ_OUT/46_probe_$a.run1.$e"; done; done
vz_stop
probe() { local arm="$1" model="$2"; shift 2
  echo "===== 46 reprobe $arm $(date -u +%H:%M) ====="
  VZ_PY_TIMEOUT=900 vz_pyc 46_rocm_fallback/probe_layout.py "$model" "$arm" "$VZ_OUT/46_probe_$arm.json" "$@" \
    > "$VZ_OUT/46_probe_$arm.log" 2>&1 || echo "[46] probe $arm failed"
  grep "RESULT VZ46_PROBE" "$VZ_OUT/46_probe_$arm.log" | cut -c1-400 || tail -5 "$VZ_OUT/46_probe_$arm.log"; }
patchctl revert >/dev/null 2>&1 || true
probe stock_skip0 "$M" --kv fp8 --skip 0
patchctl apply; probe patched_skip0 "$M" --kv fp8 --skip 0; patchctl revert
probe stock_fp8 "$M" --kv fp8
python3 "$HERE/46_rocm_fallback/summarize_46.py" "$VZ_OUT" > "$VZ_OUT/46_summary.md"; grep -A12 "^## Checks" "$VZ_OUT/46_summary.md"
echo REPROBE_DONE
