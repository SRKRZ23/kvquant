#!/usr/bin/env bash
# FULL 56: split-KV for vLLM's ROCm Triton fallback decode (the slow path behind 11 census findings).
#  A. kernel search (search.py): stock 2D kernel vs split-KV over segments x tile x warps x stages on the census
#     fallback shapes (9 groups x batch {1,4,16,32,64} x 2 contexts), correctness vs stock + fp32 reference,
#     then fits the graph-safe serving rule -> 56_rule.json.                      FULL ~30-40 min, FAST(--quick) ~15 min
#  B. end to end: hook installed in the container's vLLM (patch_splitkv.py, reverted on exit); per group
#     stock ROCM_ATTN / ROCM_ATTN + split-KV (VZ56_SPLIT=1) / AITER unified: TPOT c1 (16K, Phi shorter), tok/s c8 4K
#     and c32 2K, GSM8K 250, J/token, activation lines in the server log.       FAST 5 groups ~75 min, FULL 9 ~2.2 h
# VZ56_MODE=FAST|FULL (default FAST), VZ56_SEARCH=FULL|QUICK (default FULL), VZ56_GSM_N (default 250).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/56_splitkv.log"; exec > >(tee -a "$V") 2>&1
MODE="${VZ56_MODE:-FAST}"; SM="${VZ56_SEARCH:-FULL}"; GSM_N="${VZ56_GSM_N:-250}"; D="$VZ_SHARED/gsm8k_test.jsonl"
C="$HERE/56_splitkv_fallback"; RULE="$VZ_OUT/56_rule.json"; mkdir -p "$VZ_OUT/56_launch"
vz_eta "56 search $SM + e2e $MODE" "$([ "$MODE" = FULL ] && echo '~2.8-3 h' || echo '~1.5-2 h')"
vz_stop
echo "===== 56 A: kernel search ($SM) $(date -u +%H:%M) ====="
Q=""; [ "$SM" = QUICK ] && Q="--quick"
docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT/56_splitkv_fallback && HF_HOME=$HF_HOME timeout 5400 python3 search.py \
   --out $VZ_OUT/56_search.json --rule $RULE $Q" > "$VZ_OUT/56_search.log" 2>&1; grep -E "RESULT|\[56\]" "$VZ_OUT/56_search.log" | tail -60
[ -s "$RULE" ] || { echo "[56] no rule written: e2e uses the built-in default rule"; echo '{}' > "$RULE"; }
python3 "$C/summarize_56.py" "$VZ_OUT" search > "$VZ_OUT/56_search.md" 2>&1; head -30 "$VZ_OUT/56_search.md"

if [ "${VZ56_E2E:-1}" != 1 ]; then vz_verdict 56_splitkv "run: search only (VZ56_E2E=0): $(grep -m1 '^VERDICT' "$VZ_OUT/56_search.md" 2>/dev/null)"; exit 0; fi
echo "===== 56 B: end to end ($MODE) $(date -u +%H:%M) ====="
pctl() { docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT/56_splitkv_fallback && python3 patch_splitkv.py $1"; }
trap 'vz_stop; pctl revert' EXIT
pctl apply || { vz_verdict 56_splitkv "run: hook did not apply -> e2e skipped; search results only"; exit 0; }
python3 "$C/cells56.py" "$MODE" "$RULE" > "$VZ_OUT/56_cells.jsonl"
N=$(wc -l < "$VZ_OUT/56_cells.jsonl"); i=0
while IFS= read -r CJ <&3; do
  i=$((i+1))
  id=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['id'])" "$CJ")
  model=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['model'])" "$CJ")
  read -r l1 l8 l32 < <(python3 -c "import json,sys;l=json.loads(sys.argv[1])['lens'];print(l['c1'],l['c8'],l['c32'])" "$CJ")
  echo "===== 56 [$i/$N] $id $(date -u +%H:%M) ====="
  vz_stop
  python3 "$HERE/49_census/cells.py" launcher "$CJ" "$VZ_PORT" "$VZ_OUT" "$HF_HOME" 56 > "$VZ_OUT/56_launch/$id.sh"
  docker exec -d "$VZ_CONTAINER" bash "$VZ_OUT/56_launch/$id.sh"
  if ! vz_wait_health "${VZ56_HEALTH_S:-1500}"; then
    echo "[56] $id did not serve"; tail -3 "$VZ_OUT/56_$id.server.log" | cut -c1-300; continue
  fi
  vz_bench1 "56_${id}_warm" "$model" 512 32 4 8
  vz_bench1 "56_${id}_c1" "$model" "$l1" 128 1 4
  vz_bench1 "56_${id}_c8" "$model" "$l8" 128 8 32
  vz_bench1 "56_${id}_c32" "$model" "$l32" 128 32 96
  [ "$GSM_N" -gt 0 ] && VZ_PY_TIMEOUT=900 vz_py 24_quant_regress/gsm24.py --model "$model" --arm "$id" --data "$D" \
      --out "$VZ_OUT/56_${id}_gsm.json" --n "$GSM_N" --conc 64 | grep RESULT
  echo "[56] $id split-KV activation lines: $(grep -c 'VZ56 split-KV active' "$VZ_OUT/56_$id.server.log" 2>/dev/null)"
done 3< "$VZ_OUT/56_cells.jsonl"
vz_stop
python3 "$C/summarize_56.py" "$VZ_OUT" e2e > "$VZ_OUT/56_summary.md" 2>&1; cat "$VZ_OUT/56_summary.md"
vz_verdict 56_splitkv "run: $(grep -m1 '^VERDICT' "$VZ_OUT/56_summary.md" 2>/dev/null || echo 'see 56_summary.md')"
exit 0
