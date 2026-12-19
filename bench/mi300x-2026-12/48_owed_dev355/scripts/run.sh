#!/usr/bin/env bash
# FULL 48 (~30-35 min): the two measurements promised in public on 2026-12-18.
#  (a) AMD forum t/11159 (Derenik Aghazarian): the one-flag workaround under load. Qwen2.5-7B-Instruct, fp8 KV +
#      skip layer 0, 2K in / 128 out x 64 concurrent (256 prompts), SAME build for all three arms:
#        stock ROCM_ATTN (auto) | stock + --attention-backend ROCM_AITER_UNIFIED_ATTN | #75569 patched ROCM_ATTN
#      plus TPOT at 32K x1 for each (ties the 4.63 / 4.64 / 63.39 numbers to this build).
#  (b) vllm #61433 (zhentaocc) / #75569 Scope line: with --block-size 32 + skip layers the quantized layers get a
#      64-token attention block -> the HIP kernel should still be skipped even with #75569. Patched arm with
#      --block-size 32: fallback warning count, the "attention block size" log line, TPOT 32K x1.
# Output: 48_summary.md (NOT posted).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/48_owed.log"; exec > >(tee -a "$V") 2>&1
[ -f "$VZ_OUT/48.env" ] && source "$VZ_OUT/48.env"
vz_eta "48 run" "~30-35 min (4 server arms)"
M="$M_SMALL"; P="46_rocm_fallback/patch_fallback.py"
SKIP="--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 0"
patchctl() { docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && python3 $P $1"; }
trap 'vz_stop; patchctl revert >/dev/null 2>&1' EXIT
patchctl revert >/dev/null 2>&1 || true
docker exec "$VZ_CONTAINER" bash -lc "python3 -c 'import vllm;print(vllm.__version__)'" > "$VZ_OUT/48_versions.txt" 2>&1
arm() {  # arm <name> <patched 0|1> <c64 0|1> <vllm args...>
  local name="$1" pat="$2" c64="$3"; shift 3
  vz_stop
  if [ "$pat" = 1 ]; then patchctl apply; else patchctl revert >/dev/null 2>&1; fi
  echo "===== 48 $name (patched=$pat, $*) $(date -u +%H:%M) ====="
  if ! VZ_CTX=32768 vz_serve_try "48_$name" "$M" "$@"; then echo "[48] $name did not serve"; return; fi
  vz_bench1 "48_${name}_warm" "$M" 512 32 4 8
  vz_bench1 "48_${name}_c1_32k" "$M" 32000 256 1 3
  [ "$c64" = 1 ] && vz_bench1 "48_${name}_c64_2k" "$M" 2048 128 64 256
  echo "[48] $name fallback warnings: $(grep -c 'falling back to Triton' "$VZ_OUT/48_$name.server.log")"
  grep -h -E "attention block size|kv cache block size" "$VZ_OUT/48_$name.server.log" | sed 's/^.*\] /[48] log: /' | head -3
}
arm stock_skip0   0 1 $SKIP
arm aiter_skip0   0 1 $SKIP --attention-backend ROCM_AITER_UNIFIED_ATTN
if [ "${VZ48_PATCH_OK:-0}" = 1 ]; then
  arm patched_skip0      1 1 $SKIP
  arm patched_skip0_bs32 1 0 $SKIP --block-size 32
fi
vz_stop; patchctl revert >/dev/null 2>&1
python3 "$HERE/48_owed/summarize_48.py" "$VZ_OUT" > "$VZ_OUT/48_summary.md"; cat "$VZ_OUT/48_summary.md"
vz_verdict 48_owed "run: $(grep -m1 '^VERDICT' "$VZ_OUT/48_summary.md" 2>/dev/null || echo 'see 48_summary.md')"
exit 0
