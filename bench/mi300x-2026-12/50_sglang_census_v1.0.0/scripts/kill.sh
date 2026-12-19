#!/usr/bin/env bash
# KILL-TEST 50 (waits for the background pull, <= 25 min): the SGLang ROCm image is present, a container starts,
# sglang imports, and launch_server --help lists --attention-backend. Records which backends this build offers.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/50_sglang.log"; exec > >(tee -a "$V") 2>&1
IMG="${VZ50_IMG:-lmsysorg/sglang-rocm:v1.0.0-rocm724-mi30x-20261215}"
for i in $(seq 1 50); do docker image inspect "$IMG" >/dev/null 2>&1 && break; sleep 30; done
docker image inspect "$IMG" >/dev/null 2>&1 || timeout 1500 docker pull "$IMG" >/dev/null 2>&1 \
  || { vz_verdict 50_census_sglang "kill: image $IMG not available -> STOP"; exit 1; }
docker rm -f sglcensus >/dev/null 2>&1
docker run -d --name sglcensus --network host --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --ipc=host --shm-size=32g -v "$VZ_SHARED:$VZ_SHARED" -e HF_HOME="$HF_HOME" \
  --entrypoint bash "$IMG" -c 'sleep infinity' >/dev/null || { vz_verdict 50_census_sglang "kill: container did not start -> STOP"; exit 1; }
docker exec sglcensus bash -lc "python3 -c 'import sglang, importlib.metadata as m;print(m.version(\"sglang\"))'" > "$VZ_OUT/50_versions.txt" 2>&1 \
  || { vz_verdict 50_census_sglang "kill: sglang does not import -> STOP"; exit 1; }
docker exec sglcensus bash -lc "python3 -m sglang.launch_server --help 2>&1" > "$VZ_OUT/50_help.txt"
python3 - "$VZ_OUT/50_help.txt" > "$VZ_OUT/50_backends.txt" <<'PY'
import re, sys
t = open(sys.argv[1], errors="ignore").read()
m = re.search(r"--attention-backend[^\n]*\{([^}]*)\}", t) or re.search(r"--attention-backend\s+\{([^}]*)\}", t, re.S)
ch = [x.strip() for x in m.group(1).split(",")] if m else []
want = [b for b in ("aiter", "triton") if b in ch]   # wave: experimental, skipped to save time
print(" ".join(["default"] + want))
PY
echo "[50] sglang $(cat "$VZ_OUT/50_versions.txt"); backends to test: $(cat "$VZ_OUT/50_backends.txt")"
grep -q -- "--attention-backend" "$VZ_OUT/50_help.txt" || { vz_verdict 50_census_sglang "kill: no --attention-backend flag -> STOP"; exit 1; }
vz_verdict 50_census_sglang "kill: sglang $(cat "$VZ_OUT/50_versions.txt") backends [$(cat "$VZ_OUT/50_backends.txt")] -> GO"; exit 0
