#!/usr/bin/env bash
# FULL 46 (~70-85 min after the image pull): candidate fix for vllm#70172 (our issue): with
# --kv-cache-dtype-skip-layers, ROCM_ATTN decode drops from the native paged-attention kernel to the Triton fallback
# (~13x slower at 32K) because the mixed-dtype cache uses a K/V-interleaved block layout (LBHNC) that fails the
# fully-packed check. The native kernel already reads block/head strides from the tensors, so the fix relaxes only
# the decode gate (patch_fallback.py == pr/ branch). Everything below runs stock vs patched on the SAME image.
#   P  probes (in-process, eager): layouts + strides + native-call counts + a profiler top-kernel table:
#      stock skip0, patched skip0, stock fp8
#   T  the PR's new test (pr_test_prefix_prefill.py -k padded_block_stride) stock (must FAIL) and patched (must PASS),
#      diagnostic test_padded_layout.py (counts native calls) both ways, then the whole PR test file patched
#      (regression; rerun stock only if something fails, to tell new from pre-existing failures)
#   S  servers, Qwen2.5-7B-Instruct, 32K: stock/patched skip0 (TPOT 32K x1 twice, 2K x64, GSM8K 1,319 chat harness,
#      lm_eval gsm8k 5-shot), stock/patched plain fp8 (TPOT twice, no-regression), stock skip0 +
#      ROCM_AITER_UNIFIED_ATTN (reference); Qwen3-8B stock/patched skip0 + stock fp8 (TPOT)
# FAST variant (~40 min): VZ46_FAST=1 -> no Qwen3-8B arms, no whole-file regression, no lm_eval.
# The patch is ALWAYS reverted on exit (trap). Output 46_summary.md (NOT posted).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/46_fallback.log"; exec > >(tee -a "$V") 2>&1
vz_eta "46 run" "~70-85 min (probes ~8, kernel tests ~10-25, 8 server arms ~45)"
D="$VZ_SHARED/gsm8k_test.jsonl"; M="$M_SMALL"; M2="${VZ46_M2:-Qwen/Qwen3-8B}"
P="46_rocm_fallback/patch_fallback.py"
patchctl() { docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 $P $1"; }
trap 'vz_stop; patchctl revert' EXIT
patchctl revert >/dev/null 2>&1 || true
docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import vllm,torch,sys;print(vllm.__version__, torch.__version__, sys.version.split()[0])'; rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-z]*'" > "$VZ_OUT/46_versions.txt" 2>&1
cat "$VZ_OUT/46_versions.txt"
SKIP="--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 0"

# ---------- P: probes ----------
vz_stop
probe() {  # probe <arm> <model> <args...>
  local arm="$1" model="$2"; shift 2
  echo "===== 46 probe $arm $(date -u +%H:%M) ====="
  VZ_PY_TIMEOUT=900 vz_pyc 46_rocm_fallback/probe_layout.py "$model" "$arm" "$VZ_OUT/46_probe_$arm.json" "$@" \
    > "$VZ_OUT/46_probe_$arm.log" 2>&1 || echo "[46] probe $arm failed (see 46_probe_$arm.log)"
  grep "RESULT VZ46_PROBE" "$VZ_OUT/46_probe_$arm.log" || tail -5 "$VZ_OUT/46_probe_$arm.log"
}
probe stock_skip0 "$M" --kv fp8 --skip 0
patchctl apply; probe patched_skip0 "$M" --kv fp8 --skip 0; patchctl revert
probe stock_fp8 "$M" --kv fp8

# ---------- T: kernel tests ----------
echo "===== 46 kernel tests $(date -u +%H:%M) ====="
docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import pytest' 2>/dev/null || pip install -q pytest" > /dev/null 2>&1
ktest() {  # ktest <tag> <pytest args...>   (full output kept: the PR needs the raw summary + timing)
  local tag="$1"; shift
  echo "\$ python3 -m pytest -q -p no:cacheprovider --durations=5 $*" > "$VZ_OUT/46_pytest_$tag.log"
  docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT/46_rocm_fallback && timeout 2400 python3 -m pytest -q -p no:cacheprovider --durations=5 $* 2>&1" \
    >> "$VZ_OUT/46_pytest_$tag.log" 2>&1
  echo "[46] pytest $tag: $(grep -E '[0-9]+ (passed|failed)' "$VZ_OUT/46_pytest_$tag.log" | tail -1)"
}
ktest pr_stock "pr_test_prefix_prefill.py -k padded_block_stride"
ktest diag_stock test_padded_layout.py
patchctl apply
ktest pr_patched "pr_test_prefix_prefill.py -k padded_block_stride"
ktest diag_patched test_padded_layout.py
if [ -z "${VZ46_FAST:-}" ]; then
  ktest file_patched pr_test_prefix_prefill.py
  if grep -qE '[0-9]+ (failed|error)' "$VZ_OUT/46_pytest_file_patched.log"; then
    patchctl revert; ktest file_stock "pr_test_prefix_prefill.py -k 'not padded_block_stride'"
  fi
fi
patchctl revert

# ---------- S: servers ----------
LMEVAL=0
if [ -z "${VZ46_FAST:-}" ]; then
  docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import lm_eval' 2>/dev/null || timeout 600 pip install -q 'lm-eval[api]'" > "$VZ_OUT/46_lmeval_install.log" 2>&1 \
    && docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import lm_eval'" 2>/dev/null && LMEVAL=1
  echo "[46] lm_eval available: $LMEVAL"
fi
arm() {  # arm <name> <patched 0|1> <model> <acc 0|1> <c64 0|1> <vllm args...>
  local name="$1" pat="$2" model="$3" acc="$4" c64="$5"; shift 5
  vz_stop
  if [ "$pat" = 1 ]; then patchctl apply; else patchctl revert; fi
  echo "===== 46 $name (patched=$pat, $model, $*) $(date -u +%H:%M) ====="
  if ! VZ_CTX=32768 vz_serve_try "46_$name" "$model" "$@"; then
    echo "[46] $name did not serve (recorded)"; echo "{\"arm\":\"$name\",\"serve_failed\":true}" > "$VZ_OUT/46_gsm_$name.json"; return
  fi
  vz_bench1 "46_${name}_warm" "$model" 512 32 4 8
  vz_bench1 "46_${name}_c1_32k" "$model" 32000 256 1 3
  vz_bench1 "46_${name}_c1_32k_r2" "$model" 32000 256 1 3
  [ "$c64" = 1 ] && vz_bench1 "46_${name}_c64_2k" "$model" 2048 128 64 256
  if [ "$acc" = 1 ]; then
    vz_py 24_quant_regress/gsm24.py --model "$model" --arm "$name" --data "$D" --out "$VZ_OUT/46_gsm_$name.json" | grep RESULT
    if [ "$LMEVAL" = 1 ]; then
      echo "[46] lm_eval gsm8k 5-shot $name"
      docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_OUT && timeout 1800 lm_eval --model local-completions \
        --model_args model=$model,base_url=http://127.0.0.1:$VZ_PORT/v1/completions,num_concurrent=64,max_retries=3,tokenized_requests=False \
        --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $VZ_OUT/46_lmeval_$name" > "$VZ_OUT/46_lmeval_$name.log" 2>&1 \
        || echo "[46] lm_eval $name failed (see 46_lmeval_$name.log)"
      grep -E "exact_match" "$VZ_OUT/46_lmeval_$name.log" | head -2
    fi
  fi
  grep -c "falling back to Triton" "$VZ_OUT/46_$name.server.log" | sed "s/^/[46] $name fallback warnings: /"
}
arm stock_skip0   0 "$M" 1 1 $SKIP
arm patched_skip0 1 "$M" 1 1 $SKIP
arm stock_fp8     0 "$M" 0 0 --kv-cache-dtype fp8
arm patched_fp8   1 "$M" 0 0 --kv-cache-dtype fp8
arm aiter_skip0   0 "$M" 0 0 $SKIP --attention-backend ROCM_AITER_UNIFIED_ATTN
if [ -z "${VZ46_FAST:-}" ]; then
  arm q3_stock_skip0   0 "$M2" 0 0 $SKIP
  arm q3_patched_skip0 1 "$M2" 0 0 $SKIP
  arm q3_stock_fp8     0 "$M2" 0 0 --kv-cache-dtype fp8
fi
vz_stop; patchctl revert
patchctl status
python3 "$HERE/46_rocm_fallback/summarize_46.py" "$VZ_OUT" > "$VZ_OUT/46_summary.md"; cat "$VZ_OUT/46_summary.md"
vz_verdict 46_rocm_fallback "run: $(grep -m1 '^VERDICT' "$VZ_OUT/46_summary.md" 2>/dev/null || echo 'see 46_summary.md')"
exit 0
