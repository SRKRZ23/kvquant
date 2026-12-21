#!/usr/bin/env bash
# RUN 90 (~30-40 min, bound 55): PR #70448 + #70443 together on one MI300X (gfx942), as the #70448 author asked
# (2026-12-20): with VLLM_ROCM_USE_AITER=0, SparseAttnIndexer.forward_hip now dispatches, and fp8_mqa_logits_torch
# materializes an [H, M, N] fp32 tensor that should OOM on long prefills; #70443 replaces it with a fused Triton kernel.
# Model: Mistral-Large-4-1T-A52B, dummy weights, first 2 layers (as idea 69), --enforce-eager, max-model-len 40960.
#   A. #70448 only, AITER=0: prompts of 4500 / 16384 / 32768 tokens (exact token ids), one at a time
#   B. #70448 + #70443, AITER=0: same prompts
#   C. #70448 + #70443, default env (AITER on): 32768 only (does the AITER path still serve; regression check)
# Then restore the nightly (verified by a re-check). Dummy weights: no accuracy claim, only "prefill completes / OOM".
# FAST variant: VZ90_LENS="4500 32768" (~25 min).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/90_longprefill.log"; exec > >(tee -a "$V") 2>&1
vz_eta "90 PR #70448 + #70443 long prefill" "~30-40 min (3 dummy-weight startups, up to 7 long prompts)"
D="$VZ_ROOT/90_pr70443_longprefill"; D69="$VZ_ROOT/69_pr70448_gfx942"; M="mistralai/Mistral-Large-4-1T-A52B"
LENS="${VZ90_LENS:-4500 16384 32768}"
dx() { docker exec "$VZ_CONTAINER" bash -lc "$1"; }
vz_stop
SP=$(dx 'python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))"')
[ -n "$SP" ] || { vz_verdict 90_pr70443_longprefill "run: could not locate the installed vllm package"; exit 0; }
dx "python3 -c 'import vllm, torch; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__)'; rocminfo | grep -m1 -o 'gfx9[0-9a-f]*'" | tee "$VZ_OUT/90_env.txt"
dx "HF_HOME=$HF_HOME python3 $D69/make_over_any.py $M 2 > $VZ_OUT/90_over.json 2> $VZ_OUT/90_over.txt" \
  || { cat "$VZ_OUT/90_over.txt"; vz_verdict 90_pr70443_longprefill "run: could not build 2-layer overrides"; exit 0; }
restore() { for p in 70443 70448; do [ -d "$VZ_OUT/90_backup_$p" ] && dx "python3 $D69/apply_multi.py $D/pr$p.diff $SP restore $VZ_OUT/90_backup_$p" | tail -1 && rm -rf "$VZ_OUT/90_backup_$p"; done; }
trap 'vz_stop; restore' EXIT
serve_probe() {  # serve_probe <tag> <env> <lens...>
  local tag="$1" envs="$2" i=0; shift 2
  vz_stop
  VZ_SERVE_ENV="TORCHINDUCTOR_COMPILE_THREADS=16 $envs" VZ_CTX=40960 VZ_PREFIX="" vz_serve "90_$tag" "$M" \
    --load-format dummy --enforce-eager --trust-remote-code --gpu-memory-utilization 0.85 \
    '--hf-overrides "$(cat '"$VZ_OUT"'/90_over.json)"'
  sleep 20
  while [ $i -lt 1500 ]; do
    dx "curl -sf http://127.0.0.1:$VZ_PORT/health >/dev/null" && break
    dx "pgrep -f '[v]llm serve' >/dev/null" || { echo "STARTUP_FAILED $(grep -hE 'Error|raise' "$VZ_OUT/90_$tag.server.log" | grep -v libtinfo | tail -1 | cut -c1-220)" | tee "$VZ_OUT/90_probe_$tag.txt"; return 1; }
    sleep 10; i=$((i+10))
  done
  [ $i -ge 1500 ] && { echo "STARTUP_TIMEOUT" | tee "$VZ_OUT/90_probe_$tag.txt"; vz_stop; return 2; }
  grep -hoE "max_num_batched_tokens=[0-9]+|chunked_prefill_enabled=[A-Za-z]+" "$VZ_OUT/90_$tag.server.log" | sort -u | head -3 | tee "$VZ_OUT/90_sched_$tag.txt"
  dx "python3 $D/probe90.py $VZ_PORT $M $*" | tee "$VZ_OUT/90_probe_$tag.txt"
  grep -hE "OutOfMemory|out of memory|HIP out of memory|Tried to allocate" "$VZ_OUT/90_$tag.server.log" | cut -c1-300 | tail -3 > "$VZ_OUT/90_oom_$tag.txt"
  grep -hE "fp8_mqa_logits|sparse_attn_indexer|forward_hip" "$VZ_OUT/90_$tag.server.log" | cut -c1-240 | tail -5 > "$VZ_OUT/90_trace_$tag.txt"
  vz_stop; return 0
}
echo "== apply #70448"; dx "python3 $D69/apply_multi.py $D/pr70448.diff $SP apply $VZ_OUT/90_backup_70448" | tail -2
echo "== A. #70448 only, AITER=0"; serve_probe a_70448_noaiter "VLLM_ROCM_USE_AITER=0" $LENS
echo "== apply #70443"; dx "python3 $D69/apply_multi.py $D/pr70443.diff $SP apply $VZ_OUT/90_backup_70443" | tail -2
echo "== B. #70448 + #70443, AITER=0"; serve_probe b_both_noaiter "VLLM_ROCM_USE_AITER=0" $LENS
echo "== C. #70448 + #70443, default env"; serve_probe c_both_default "" 32768
trap - EXIT; vz_stop; restore
for p in 70448 70443; do dx "python3 $D69/apply_multi.py $D/pr$p.diff $SP check /tmp/none" | grep -q APPLY_OK && echo "restore check #$p: clean (diff applies again)" || echo "restore check #$p: NOT clean"; done | tee "$VZ_OUT/90_restore.txt"
python3 "$D/summarize_90.py" "$VZ_OUT" | tee "$VZ_OUT/90_summary.md"
vz_verdict 90_pr70443_longprefill "run: $(grep -m1 '^VERDICT' "$VZ_OUT/90_summary.md" || echo 'see 90_summary.md')"
exit 0
