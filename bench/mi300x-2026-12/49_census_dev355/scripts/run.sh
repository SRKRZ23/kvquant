#!/usr/bin/env bash
# FULL 49: ROCm Fast-Path Census for vLLM on MI300X. For each cell (model x group x attention backend):
#   serve (exact command from cells.py) -> warmup -> TPOT at ~16K context x1 (4 prompts) -> [FULL] 2K x32 tok/s
#   -> GSM8K first VZ49_GSM_N questions (paired across backends of a group) -> parse the log (backend table,
#   "falling back to Triton" lines + the guard's reasons if 51's patch is applied, block-size lines, errors).
# An explicit-backend cell whose backend equals what auto picked in that group is not re-run (same_as).
# Then: summarize_49.py (matrix md/csv/html, findings, guard check) and kernel probes for the top findings.
# ETA: FULL 81 cells (incl. 3 x 70B FP8-KV) -> ~60 run after dedup, ~2.5-3 h. FAST (VZ49_MODE=FAST) 21 -> ~15 run, ~35-45 min.
# VZ49_GUARD=1 (default) applies 51's logging patch (reasons in the fallback warning) for the whole census and
# reverts it on exit; if it does not apply, the census runs on stock vLLM and says so.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/49_census.log"; exec > >(tee -a "$V") 2>&1
MODE="${VZ49_MODE:-FULL}"; GSM_N="${VZ49_GSM_N:-250}"; D="$VZ_SHARED/gsm8k_test.jsonl"
vz_eta "49 census $MODE" "$([ "$MODE" = FULL ] && echo '~2.5-3 h' || echo '~35-45 min')"
C="$HERE/49_census"; mkdir -p "$VZ_OUT/49_launch"
docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import vllm,torch;print(vllm.__version__, torch.__version__)'; rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-z]*'" > "$VZ_OUT/49_versions.txt" 2>&1
cat "$VZ_OUT/49_versions.txt"
vz_stop; sleep 3; python3 "$HERE/common/power.py" idle "$VZ_OUT/49_power_idle.json" 10 || true   # idle board watts, no server

GUARD=0
guardctl() { docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 51_fastpath_guard/guard_patch.py $1"; }
trap 'vz_stop; [ "$GUARD" = 1 ] && guardctl revert' EXIT
if [ "${VZ49_GUARD:-1}" = 1 ] && [ -f "$HERE/51_fastpath_guard/guard_patch.py" ]; then
  if guardctl apply; then GUARD=1; echo "[49] guard patch applied (fallback warnings carry reasons)"; else echo "[49] guard patch did NOT apply: census runs on stock vLLM"; fi
fi
echo "export VZ49_GUARD_APPLIED=$GUARD" > "$VZ_OUT/49.env"

python3 "$C/cells.py" "$MODE" > "$VZ_OUT/49_cells.jsonl"
N=$(wc -l < "$VZ_OUT/49_cells.jsonl"); i=0
declare -A AUTO_PICK
while IFS= read -r CJ <&3; do
  i=$((i+1))
  id=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['id'])" "$CJ")
  model=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['model'])" "$CJ")
  group=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['group'])" "$CJ")
  be=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['backend'])" "$CJ")
  inl=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['in_len'])" "$CJ")
  echo "===== 49 [$i/$N] $id $(date -u +%H:%M) ====="
  if ! grep -qx "$model" "$VZ_OUT/49_models_ok.txt"; then echo "[49] $id skipped (model unavailable)"; continue; fi
  if [ "$be" != auto ] && [ "${AUTO_PICK[$group]:-}" = "$be" ]; then
    echo "[49] $id = what auto picked in $group: not re-run"
    python3 "$C/parse_cell.py" "$VZ_OUT" "$CJ" 0 "same_as=${group}.auto"; continue
  fi
  vz_stop
  python3 "$C/cells.py" launcher "$CJ" "$VZ_PORT" "$VZ_OUT" "$HF_HOME" > "$VZ_OUT/49_launch/$id.sh"
  docker exec -d "$VZ_CONTAINER" bash "$VZ_OUT/49_launch/$id.sh"
  if ! vz_wait_health "${VZ49_HEALTH_S:-1200}"; then
    echo "[49] $id did not serve"; tail -3 "$VZ_OUT/49_$id.server.log" | cut -c1-300
    python3 "$C/parse_cell.py" "$VZ_OUT" "$CJ" 1; continue
  fi
  vz_bench1 "49_${id}_warm" "$model" 512 32 4 8
  vz_bench1 "49_${id}_c1" "$model" "$inl" 128 1 4
  [ "$MODE" = FULL ] && vz_bench1 "49_${id}_c32" "$model" 2048 128 32 96
  [ "$GSM_N" -gt 0 ] && VZ_PY_TIMEOUT=900 vz_py 24_quant_regress/gsm24.py --model "$model" --arm "$id" --data "$D" \
      --out "$VZ_OUT/49_${id}_gsm.json" --n "$GSM_N" --conc 64 | grep RESULT
  # long-context fidelity for the KV formats (GSM8K prompts are short; KV quant errors show at long context):
  # 20 questions x 4 hidden 6-digit codes in an ~18K-token haystack, same seed -> same questions for every format
  if [ "$be" = auto ] && [ "${VZ49_NEEDLES:-1}" = 1 ]; then case "$group" in qwen25.base|qwen25.fp8|qwen25.uq4|llama70.fp8)
    VZ_PY_TIMEOUT=900 vz_py 07_longctx_kv_tradeoff/goodq.py --base "http://127.0.0.1:$VZ_PORT" --ctx 18432 --n 20 --k 4 \
      --mean-gap 1 --seed 303 --req-timeout 600 --label "$id" --out "$VZ_OUT/49_${id}_needle.json" | grep SUMMARY | cut -c1-300 ;; esac; fi
  out=$(python3 "$C/parse_cell.py" "$VZ_OUT" "$CJ" 0); echo "$out"
  if [ "$be" = auto ]; then
    AUTO_PICK[$group]=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));p=d.get('picked') or [];print(p[0] if len(p)==1 else '')" "$VZ_OUT/49_$id.cell.json")
    echo "[49] auto in $group picked: ${AUTO_PICK[$group]:-mixed/unknown}"
  fi
done 3< "$VZ_OUT/49_cells.jsonl"
vz_stop

python3 "$C/summarize_49.py" "$VZ_OUT" > "$VZ_OUT/49_summary.md"; head -40 "$VZ_OUT/49_summary.md"

# kernel probes for the top findings (slow cell + best cell of the group), in-process eager, ~2-3 min each
NP="${VZ49_PROBES:-6}"
python3 -c "import json;F=json.load(open('$VZ_OUT/49_findings.json'));[print(c) for f in F[:$NP] for c in (f['slow_cell'],f['best_cell']) if c]" 2>/dev/null \
  | awk '!s[$0]++' > "$VZ_OUT/49_probe_list.txt"
while IFS= read -r pid <&3; do
  CJ=$(grep -F "\"id\": \"$pid\"" "$VZ_OUT/49_cells.jsonl" | head -1); [ -n "$CJ" ] || continue
  echo "===== 49 probe $pid $(date -u +%H:%M) ====="
  vz_stop
  VZ_PY_TIMEOUT=900 vz_pyc 49_census/probe_kernels.py "$CJ" "$VZ_OUT/49_probe_$pid.json" > "$VZ_OUT/49_probe_$pid.log" 2>&1 \
    || echo "[49] probe $pid failed (see 49_probe_$pid.log)"
  grep "RESULT VZ49_PROBE" "$VZ_OUT/49_probe_$pid.log" || tail -3 "$VZ_OUT/49_probe_$pid.log"
done 3< "$VZ_OUT/49_probe_list.txt"
python3 "$C/summarize_49.py" "$VZ_OUT" > "$VZ_OUT/49_summary.md"
vz_verdict 49_census "run: $(grep -m1 '^VERDICT' "$VZ_OUT/49_summary.md" 2>/dev/null || echo 'see 49_summary.md')"
exit 0
