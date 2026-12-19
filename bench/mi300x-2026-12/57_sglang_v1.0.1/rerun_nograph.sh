#!/usr/bin/env bash
# One-off (~5 min): rerun 57's no-graph arm with the SGLang 1.0 flag names (--disable-cuda-graph was removed),
# then re-summarize 57. Run on the droplet host after ALL_DONE: bash 57_sglang_phi3_recheck/rerun_nograph.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
exec > >(tee -a "$VZ_OUT/57_sglang.log") 2>&1
IMG="${VZ57_IMG:-lmsysorg/sglang-rocm:v1.0.1-rocm724-mi30x}"; SP=30001; id=phi3mini.aiter_nograph; model=microsoft/Phi-3-mini-4k-instruct
docker rm -f sgl57 >/dev/null 2>&1
docker run -d --name sgl57 --network host --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined \
  --ipc=host --shm-size=16g -v "$VZ_SHARED:$VZ_SHARED" -e HF_HOME="$HF_HOME" --entrypoint bash "$IMG" -c 'sleep infinity' >/dev/null
echo "===== 57 $id (rerun, SGLang 1.0 flags) $(date -u +%H:%M) ====="
docker exec -d sgl57 bash -lc "HF_HOME=$HF_HOME GLOO_SOCKET_IFNAME=lo python3 -m sglang.launch_server --model-path $model --host 127.0.0.1 --port $SP \
   --context-length 4096 --mem-fraction-static 0.85 --attention-backend aiter --disable-decode-cuda-graph --disable-prefill-cuda-graph > $VZ_OUT/57_$id.server.log 2>&1"
ok=0; for i in $(seq 1 240); do docker exec sgl57 bash -lc "curl -sf http://127.0.0.1:$SP/health >/dev/null" && { ok=1; break; }
  [ $i -gt 12 ] && ! docker exec sgl57 bash -lc "pgrep -f '[s]glang.launch_server' >/dev/null" && break; sleep 5; done
if [ "$ok" = 1 ]; then
  docker exec sgl57 bash -lc "cd $VZ_ROOT && GSM24_ALL=1 timeout 1200 python3 24_quant_regress/gsm24.py --base http://127.0.0.1:$SP --model '$model' \
    --arm 57_$id --data $VZ_SHARED/gsm8k_test.jsonl --out $VZ_OUT/57_${id}_gsm.json --n 250 --conc 64" | grep RESULT
else echo "[57] $id did not serve"; tail -3 "$VZ_OUT/57_$id.server.log" | cut -c1-300; fi
docker rm -f sgl57 >/dev/null 2>&1
python3 "$HERE/57_sglang_phi3_recheck/summarize_57.py" "$VZ_OUT" > "$VZ_OUT/57_summary.md"; cat "$VZ_OUT/57_summary.md"
touch "$VZ_OUT/57b.done"
