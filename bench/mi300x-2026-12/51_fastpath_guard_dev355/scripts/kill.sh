#!/usr/bin/env bash
# KILL-TEST 51 (~10 s, GPU-free): the installed vLLM still has the fallback-warning text and layout check the guard
# patch hooks into. If not, STOP: rebase guard.patch on the new main first.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/51_guard.log"; exec > >(tee -a "$V") 2>&1
docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 51_fastpath_guard/guard_patch.py check" \
  || { vz_verdict 51_fastpath_guard "kill: patch target changed upstream -> STOP (rebase guard.patch)"; exit 1; }
vz_verdict 51_fastpath_guard "kill: patch target OK -> GO"; exit 0
