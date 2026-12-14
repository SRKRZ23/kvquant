# --- 10 re-run (added 2026-12-10): the first 10 pass served "fp8skip0" WITHOUT --kv-cache-dtype-skip-layers
# (preflight grepped plain `vllm serve --help`; the flag is only in --help=all -> HAS_SKIP_LAYERS=0), so its perf arms
# were plain fp8. Re-measure the real #70172 config with the same bench cells, new file names (10s_*).
# 2026-12-10 evening: the default-backend arm is DONE (78.31 ms, pulled). The old "aiter" arm used AITER env vars,
# which vLLM 0.35 ignores for backend choice ("Overriding with ROCM_ATTN") -> use the --attention-backend FLAG and
# also re-measure the TRITON_ATTN workaround from the issue. Check `attention_backend` in non-default args after.
if want 10s; then
for BE in ROCM_AITER_UNIFIED_ATTN TRITON_ATTN; do
  NAME=fp8skip0real_$(echo "$BE" | tr 'A-Z' 'a-z')
  vz_stop
  if VZ_CTX=32768 vz_serve_try "10s_$NAME" "$M_SMALL" --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 0 --attention-backend "$BE"; then
    grep -c "Cannot use ROCm custom paged attention" "$VZ_OUT/10s_$NAME.server.log" > "$VZ_OUT/10s_$NAME.fallback_count.txt"
    vz_bench1 "10s_${NAME}_warm" "$M_SMALL" 512 32 4 8
    vz_bench1 "10s_${NAME}_c1_32k" "$M_SMALL" 32000 256 1 3
    vz_bench1 "10s_${NAME}_c64_2k" "$M_SMALL" 2048 128 64 256
  else
    echo "[topup3] 10s $NAME did not serve"
  fi
done
vz_stop
echo "[topup3] 10s done $(date -u +%H:%M)"
fi
