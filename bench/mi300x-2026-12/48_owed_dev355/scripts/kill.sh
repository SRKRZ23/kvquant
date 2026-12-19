#!/usr/bin/env bash
# KILL-TEST 48 (~1 min, GPU-free): the two open public promises of 12-18 need --kv-cache-dtype-skip-layers and the
# #75569 patch target (46_rocm_fallback/patch_fallback.py check). Without the patch target only part (a) runs.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/48_owed.log"; exec > >(tee -a "$V") 2>&1
docker exec "$VZ_CONTAINER" bash -lc "vllm serve --help=all 2>&1 | grep -q -- '--kv-cache-dtype-skip-layers'" \
  || { vz_verdict 48_owed "kill: no --kv-cache-dtype-skip-layers in this build -> STOP"; exit 1; }
if docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 46_rocm_fallback/patch_fallback.py check" >/dev/null 2>&1; then
  echo "export VZ48_PATCH_OK=1" > "$VZ_OUT/48.env"
else
  echo "export VZ48_PATCH_OK=0" > "$VZ_OUT/48.env"; echo "[48] #75569 patch target changed upstream: part (b) skipped"
fi
vz_verdict 48_owed "kill: flag OK (patch_ok=$(grep -o '[01]$' "$VZ_OUT/48.env")) -> GO"; exit 0
