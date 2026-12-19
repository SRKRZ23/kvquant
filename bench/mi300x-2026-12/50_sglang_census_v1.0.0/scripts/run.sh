#!/usr/bin/env bash
# FULL 50: the census on SGLang (same models as 49, same client: vLLM's bench + GSM8K from the vLLM container, so
# numbers compare across engines). Per cell: launch_server with the default or an explicit --attention-backend,
# TPOT at ~16K x1 (4 prompts), GSM8K first 250, and every warning/fallback line in the server log.
# ETA: FAST (VZ49_MODE=FAST) 4 models x 3 backends ~30 min; FULL 7 models ~55 min (+ image pull, started early).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/50_sglang.log"; exec > >(tee -a "$V") 2>&1
MODE="${VZ49_MODE:-FULL}"; SP="${VZ50_PORT:-30000}"; D="$VZ_SHARED/gsm8k_test.jsonl"
GW=$(docker network inspect bridge -f '{{(index .IPAM.Config 0).Gateway}}' 2>/dev/null || echo 172.17.0.1)
BACKENDS=$(cat "$VZ_OUT/50_backends.txt" 2>/dev/null || echo default)
MODELS="qwen25 ministral gptoss graniteh"; [ "$MODE" = FULL ] && MODELS="$MODELS qwen3 phi3mini olmo3"
vz_eta "50 sglang $MODE" "$([ "$MODE" = FULL ] && echo '~55 min' || echo '~30 min')"
sstop() { docker exec sglcensus bash -lc "pkill -f '[s]glang.launch_server' || true; sleep 3; pkill -9 -f '[s]glang' 2>/dev/null || true"; sleep 5; }
trap 'sstop; docker rm -f sglcensus >/dev/null 2>&1' EXIT
vz_stop   # free the GPU from any vLLM server
for mk in $MODELS; do
  read -r model maxpos < <(python3 -c "import sys;sys.path.insert(0,'$HERE/49_census');from cells import MODELS as M;h,f=M['$mk'];print(h,f['maxpos'])")
  grep -qx "$model" "$VZ_OUT/49_models_ok.txt" 2>/dev/null || [ ! -f "$VZ_OUT/49_models_ok.txt" ] || { echo "[50] $model unavailable, skipped"; continue; }
  inl=$(( maxpos - 512 < 16000 ? maxpos - 512 : 16000 )); ctx=$(( maxpos < 20480 ? maxpos : 20480 ))
  for be in $BACKENDS; do
    id="$mk.$be"; echo "===== 50 $id $(date -u +%H:%M) ====="
    sstop
    extra=""; [ "$be" != default ] && extra="--attention-backend $be"
    docker exec -d sglcensus bash -lc "HF_HOME=$HF_HOME GLOO_SOCKET_IFNAME=lo python3 -m sglang.launch_server --model-path $model --host 127.0.0.1 --port $SP \
       --context-length $ctx --mem-fraction-static 0.85 $extra > $VZ_OUT/50_$id.server.log 2>&1"
    ok=0; for i in $(seq 1 240); do curl -sf "http://127.0.0.1:$SP/health" >/dev/null 2>&1 && { ok=1; break; }
      [ $i -gt 12 ] && ! docker exec sglcensus bash -lc "pgrep -f '[s]glang.launch_server' >/dev/null" && break; sleep 5; done
    if [ "$ok" != 1 ]; then echo "[50] $id did not serve"; tail -3 "$VZ_OUT/50_$id.server.log" | cut -c1-300
      python3 "$HERE/50_census_sglang/parse_sgl.py" "$VZ_OUT" "$id" "$model" 1; continue; fi
    REACH=1; docker exec "$VZ_CONTAINER" bash -lc "curl -sf --max-time 5 http://$GW:$SP/health >/dev/null" || REACH=0
    if [ "$REACH" = 0 ]; then
      echo "[50] vLLM container cannot reach $GW:$SP: stdlib client inside sglcensus (marked client=stdlib)"
      docker exec sglcensus bash -lc "cd $VZ_ROOT && HF_HOME=$HF_HOME timeout 1200 python3 50_census_sglang/tpot_client.py --base http://127.0.0.1:$SP \
        --model '$model' --in-len $inl --out-len 128 --n 4 --out $VZ_OUT/50_${id}_c1.json" | grep RESULT
      docker exec sglcensus bash -lc "cd $VZ_ROOT && timeout 900 python3 24_quant_regress/gsm24.py --base http://127.0.0.1:$SP --model '$model' \
        --arm $id --data $D --out $VZ_OUT/50_${id}_gsm.json --n 250 --conc 64" | grep RESULT
      python3 "$HERE/50_census_sglang/parse_sgl.py" "$VZ_OUT" "$id" "$model" 0; continue
    fi
    for tag in warm c1; do
      if [ $tag = warm ]; then a="--random-input-len 512 --random-output-len 32 --max-concurrency 4 --num-prompts 8"
      else a="--random-input-len $inl --random-output-len 128 --max-concurrency 1 --num-prompts 4"; fi
      docker exec "$VZ_CONTAINER" bash -lc "timeout 1200 vllm bench serve --backend openai --base-url http://$GW:$SP --model '$model' \
        --dataset-name random $a --save-result --result-dir $VZ_OUT --result-filename 50_${id}_$tag.json" > /dev/null 2>&1 \
        || echo "[50] bench $tag failed for $id"
    done
    docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && timeout 900 python3 24_quant_regress/gsm24.py --base http://$GW:$SP --model '$model' \
      --arm $id --data $D --out $VZ_OUT/50_${id}_gsm.json --n 250 --conc 64" | grep RESULT
    python3 "$HERE/50_census_sglang/parse_sgl.py" "$VZ_OUT" "$id" "$model" 0
  done
done
sstop
python3 "$HERE/50_census_sglang/summarize_50.py" "$VZ_OUT" > "$VZ_OUT/50_summary.md"; cat "$VZ_OUT/50_summary.md"
vz_verdict 50_census_sglang "run: $(grep -m1 '^VERDICT' "$VZ_OUT/50_summary.md" 2>/dev/null || echo 'see 50_summary.md')"
exit 0
