#!/usr/bin/env bash
# FULL 51 (~20-25 min): fastpath-guard = log WHY the ROCm HIP paged-attention kernel is skipped (guard.patch, branch
# rocm-log-paged-attn-skip-reasons in 46_rocm_fallback/pr/vllm, 1 commit, DCO, NOT pushed).
#  U  the PR's unit test (skip reasons == predicate over a 10,800-case grid x 3 archs) on the patched install
#  K  known configs on ROCM_ATTN, one short request each, the logged reasons must name the cause:
#       qwen25 base (control: NO warning), qwen25 --block-size 64, qwen25 fp8+skip0, ministral (sliding window),
#       phi3mini (head 96 + sliding window), graniteh (hybrid page)
#  O  overhead: qwen25 --block-size 64 (fallback path), TPOT 16K x1, guard vs stock, 2 runs each
#  C  if 49 ran with the guard: share of census fallbacks that carry a reason
# Output 51_summary.md (NOT posted).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/51_guard.log"; exec > >(tee -a "$V") 2>&1
vz_eta "51 run" "~20-25 min (unit test, 6 short serves, 2 overhead arms)"
G="51_fastpath_guard"
guardctl() { docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 $G/guard_patch.py $1"; }
trap 'vz_stop; guardctl revert >/dev/null 2>&1' EXIT
guardctl revert >/dev/null 2>&1; guardctl apply || { vz_verdict 51_fastpath_guard "run: patch did not apply"; exit 0; }

echo "===== 51 U unit test $(date -u +%H:%M) ====="
docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import pytest' 2>/dev/null || pip install -q pytest" >/dev/null 2>&1
docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT/$G && timeout 900 python3 -m pytest -q -p no:cacheprovider test_rocm_paged_attention_skip_reasons.py 2>&1" \
  > "$VZ_OUT/51_pytest.log" 2>&1; tail -2 "$VZ_OUT/51_pytest.log"

known() {  # known <tag> <model> <maxlen> <args...>
  local tag="$1" model="$2" ml="$3"; shift 3
  vz_stop; echo "===== 51 K $tag $(date -u +%H:%M) ====="
  if VZ_PREFIX="" VZ_CTX="$ml" vz_serve_try "51_$tag" "$model" --attention-backend ROCM_ATTN "$@"; then
    vz_bench1 "51_${tag}_req" "$model" 1024 32 1 2
  else echo "[51] $tag did not serve"; fi
  echo "[51] $tag: $(grep -h 'falling back to Triton' "$VZ_OUT/51_$tag.server.log" | sed 's/.*attention kernel/kernel/' | sort -u | head -3)"
}
known q25_base   Qwen/Qwen2.5-7B-Instruct 8192
known q25_bs64   Qwen/Qwen2.5-7B-Instruct 8192 --block-size 64
known q25_skip0  Qwen/Qwen2.5-7B-Instruct 8192 --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 0
known ministral  mistralai/Ministral-8B-Instruct-2410 8192
known phi3mini   microsoft/Phi-3-mini-4k-instruct 4096
known graniteh   ibm-granite/granite-4.0-h-tiny 8192

ovh() {  # ovh <tag> <guard 0|1>
  vz_stop; if [ "$2" = 1 ]; then guardctl apply >/dev/null; else guardctl revert >/dev/null; fi
  echo "===== 51 O $1 (guard=$2) $(date -u +%H:%M) ====="
  VZ_PREFIX="" VZ_CTX=20480 vz_serve_try "51_$1" Qwen/Qwen2.5-7B-Instruct --attention-backend ROCM_ATTN --block-size 64 || return
  vz_bench1 "51_${1}_warm" Qwen/Qwen2.5-7B-Instruct 512 32 4 8
  vz_bench1 "51_${1}_c1" Qwen/Qwen2.5-7B-Instruct 16000 128 1 4
  vz_bench1 "51_${1}_c1_r2" Qwen/Qwen2.5-7B-Instruct 16000 128 1 4
}
ovh ovh_guard 1
ovh ovh_stock 0
vz_stop; guardctl revert >/dev/null 2>&1
python3 "$HERE/$G/summarize_51.py" "$VZ_OUT" > "$VZ_OUT/51_summary.md"; cat "$VZ_OUT/51_summary.md"
vz_verdict 51_fastpath_guard "run: $(grep -m1 '^VERDICT' "$VZ_OUT/51_summary.md" 2>/dev/null || echo 'see 51_summary.md')"
exit 0
