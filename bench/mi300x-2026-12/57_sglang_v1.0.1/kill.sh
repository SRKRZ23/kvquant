#!/usr/bin/env bash
# KILL-TEST 57 (<= 25 min, mostly the image pull started at session start): SGLang v1.0.1 ROCm image present,
# container starts, sglang imports, `python3 -m sglang.check_env` runs (saved for sgl-project/sglang#59561).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/57_sglang.log"; exec > >(tee -a "$V") 2>&1
IMG="${VZ57_IMG:-lmsysorg/sglang-rocm:v1.0.1-rocm724-mi30x}"
D="$VZ_SHARED/gsm8k_test.jsonl"
[ -s "$D" ] || curl -sfL --max-time 120 -o "$D" https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
for i in $(seq 1 50); do docker image inspect "$IMG" >/dev/null 2>&1 && break; sleep 30; done
docker image inspect "$IMG" >/dev/null 2>&1 || timeout 1500 docker pull "$IMG" >/dev/null 2>&1 \
  || { vz_verdict 57_sglang_recheck "kill: image $IMG not available -> STOP"; exit 1; }
docker rm -f sgl57 >/dev/null 2>&1
docker run -d --name sgl57 --network host --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --ipc=host --shm-size=32g -v "$VZ_SHARED:$VZ_SHARED" -e HF_HOME="$HF_HOME" \
  --entrypoint bash "$IMG" -c 'sleep infinity' >/dev/null || { vz_verdict 57_sglang_recheck "kill: container did not start -> STOP"; exit 1; }
docker exec sgl57 bash -lc "python3 -c 'import importlib.metadata as m;print(m.version(\"sglang\"))'" 2>/dev/null > "$VZ_OUT/57_versions.txt" \
  || { vz_verdict 57_sglang_recheck "kill: sglang does not import -> STOP"; exit 1; }
docker exec sgl57 bash -lc "timeout 300 python3 -m sglang.check_env" > "$VZ_OUT/57_check_env.txt" 2>&1 || echo "[57] check_env returned non-zero (kept its output)"
echo "[57] image $IMG, sglang $(cat "$VZ_OUT/57_versions.txt"); check_env lines: $(wc -l < "$VZ_OUT/57_check_env.txt")"
vz_verdict 57_sglang_recheck "kill: sglang $(cat "$VZ_OUT/57_versions.txt") -> GO"; exit 0
