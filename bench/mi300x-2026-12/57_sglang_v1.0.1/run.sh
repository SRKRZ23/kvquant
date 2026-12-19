#!/usr/bin/env bash
# FULL 57 (~30-35 min): sgl-project/sglang#59561 on the v1.0.1 image. Phi-3-mini GSM8K 250 on aiter vs triton (the
# report), aiter with --disable-cuda-graph (graph or kernel?), Phi-2 aiter vs triton (head size 80: is it head size?),
# Qwen2.5-7B aiter (head 128 control). Every answer saved (GSM24_ALL=1), and the issue's exact curl run verbatim on
# Phi-3 aiter and triton (the issue said that curl was only the request shape; now it is run).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/57_sglang.log"; exec > >(tee -a "$V") 2>&1
SP="${VZ57_PORT:-30001}"; D="$VZ_SHARED/gsm8k_test.jsonl"; N="${VZ57_GSM_N:-250}"
vz_eta "57 sglang recheck" "~30-35 min"
sstop() { docker exec sgl57 bash -lc "pkill -f '[s]glang.launch_server' || true; sleep 3; pkill -9 -f '[s]glang' 2>/dev/null || true"; sleep 5; }
trap 'sstop; docker rm -f sgl57 >/dev/null 2>&1' EXIT
vz_stop
# id | model | context | extra args
ARMS="phi3mini.aiter|microsoft/Phi-3-mini-4k-instruct|4096|--attention-backend aiter
phi3mini.triton|microsoft/Phi-3-mini-4k-instruct|4096|--attention-backend triton
phi3mini.aiter_nograph|microsoft/Phi-3-mini-4k-instruct|4096|--attention-backend aiter --disable-decode-cuda-graph --disable-prefill-cuda-graph
phi2.aiter|microsoft/phi-2|2048|--attention-backend aiter
phi2.triton|microsoft/phi-2|2048|--attention-backend triton
qwen25.aiter|Qwen/Qwen2.5-7B-Instruct|20480|--attention-backend aiter"
while IFS='|' read -r id model ctx extra <&3; do
  echo "===== 57 $id $(date -u +%H:%M) ====="
  sstop
  docker exec -d sgl57 bash -lc "HF_HOME=$HF_HOME GLOO_SOCKET_IFNAME=lo python3 -m sglang.launch_server --model-path $model --host 127.0.0.1 --port $SP \
     --context-length $ctx --mem-fraction-static 0.85 $extra > $VZ_OUT/57_$id.server.log 2>&1"
  ok=0; for i in $(seq 1 240); do docker exec sgl57 bash -lc "curl -sf http://127.0.0.1:$SP/health >/dev/null" && { ok=1; break; }
    [ $i -gt 12 ] && ! docker exec sgl57 bash -lc "pgrep -f '[s]glang.launch_server' >/dev/null" && break; sleep 5; done
  if [ "$ok" != 1 ]; then echo "[57] $id did not serve"; tail -3 "$VZ_OUT/57_$id.server.log" | cut -c1-300; continue; fi
  case "$id" in phi3mini.aiter|phi3mini.triton)
    docker exec sgl57 bash -lc "curl -s http://127.0.0.1:$SP/v1/chat/completions -H 'Content-Type: application/json' \
      -d @$VZ_ROOT/57_sglang_phi3_recheck/repro.json" > "$VZ_OUT/57_${id}_curl.json"
    python3 -c "import json;d=json.load(open('$VZ_OUT/57_${id}_curl.json'));print('[57] curl',d['choices'][0]['message']['content'][:300].replace(chr(10),' | '))" 2>/dev/null \
      || head -c 300 "$VZ_OUT/57_${id}_curl.json" ;;
  esac
  docker exec sgl57 bash -lc "cd $VZ_ROOT && GSM24_ALL=1 timeout 1200 python3 24_quant_regress/gsm24.py --base http://127.0.0.1:$SP --model '$model' \
    --arm 57_$id --data $D --out $VZ_OUT/57_${id}_gsm.json --n $N --conc 64" | grep RESULT
done 3<<< "$ARMS"
sstop
python3 "$HERE/57_sglang_phi3_recheck/summarize_57.py" "$VZ_OUT" > "$VZ_OUT/57_summary.md"; cat "$VZ_OUT/57_summary.md"
vz_verdict 57_sglang_recheck "run: $(grep -m1 '^VERDICT' "$VZ_OUT/57_summary.md" 2>/dev/null || echo 'see 57_summary.md')"
exit 0
