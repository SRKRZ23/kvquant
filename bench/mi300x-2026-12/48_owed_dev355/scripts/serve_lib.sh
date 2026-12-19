#!/usr/bin/env bash
# Shared helpers to start a vLLM-ROCm server inside the nightly container, wait for /health,
# run a benchmark, and tear the server down. Runs ON the droplet (host executes `docker exec`).
set -u

# vz_serve <name> <model> <extra vllm args...> -> starts `vllm serve` in the container, backgrounded,
# writes server log to $VZ_OUT/<name>.server.log, exports VZ_PID of the in-container server.
vz_serve() {
  local name="$1" model="$2"; shift 2
  echo "[serve] $name  model=$model  args: $*"
  docker exec -d "$VZ_CONTAINER" bash -lc \
    "${VZ_SERVE_ENV:-} HF_HOME=$HF_HOME vllm serve '$model' --port $VZ_PORT --max-model-len $VZ_CTX ${VZ_PREFIX-} $* \
       > $VZ_OUT/${name}.server.log 2>&1"
}

# vz_wait_health <timeout_s> -> poll /health until ready or timeout. Returns 1 on timeout.
vz_wait_health() {
  local t="${1:-900}" i=0
  while [ "$i" -lt "$t" ]; do
    if docker exec "$VZ_CONTAINER" bash -lc "curl -sf http://127.0.0.1:$VZ_PORT/health >/dev/null"; then return 0; fi
    # fail fast (added 2026-12-10): a crashed server used to cost the full timeout (11: 2 x 30 min idle GPU)
    if [ "$i" -ge 30 ] && ! docker exec "$VZ_CONTAINER" bash -lc "pgrep -f '[v]llm serve' >/dev/null"; then
      echo "[serve] server process exited after ${i}s (see the server log)"; return 1
    fi
    sleep 5; i=$((i+5))
  done
  echo "[serve] HEALTH TIMEOUT after ${t}s"; return 1
}

# vz_warmup <model> -> one short bench to warm HIP graphs/compile BEFORE the measured runs. The first
# measured bench against a just-healthy server returned 3.31 tok/s (cold); a throwaway warmup fixes that.
vz_warmup() {
  local model="$1"
  echo "[warmup] $model"
  docker exec "$VZ_CONTAINER" bash -lc \
    "vllm bench serve --model '$model' --host 127.0.0.1 --port $VZ_PORT \
       --dataset-name random --random-input-len 512 --random-output-len 32 \
       --max-concurrency 4 --num-prompts 12 2>/dev/null" >/dev/null 2>&1 || true
}

# vz_bench <name> <model> -> warm up once, then run vLLM's benchmark across the concurrency sweep.
# Uses VZ_RIN/VZ_ROUT (matched to the run that actually worked). NO --ignore-eos. Emits per-concurrency json.
vz_bench() {
  local name="$1" model="$2" c
  vz_warmup "$model"
  for c in $VZ_CONC; do
    echo "[bench] $name conc=$c (in=$VZ_RIN out=$VZ_ROUT)"
    docker exec "$VZ_CONTAINER" bash -lc \
      "vllm bench serve --model '$model' --host 127.0.0.1 --port $VZ_PORT \
         --dataset-name random --random-input-len $VZ_RIN --random-output-len $VZ_ROUT \
         --max-concurrency $c --num-prompts $VZ_NREQ \
         --save-result --result-dir $VZ_OUT --result-filename ${name}.c${c}.json" \
      || echo "[bench] FAIL ${name} c=$c (continuing)"
  done
}

# vz_stop -> kill any vllm server in the container so the next idea starts clean.
# Waits until the engine-core child is gone too (an 80 GB model must free HBM before the next serve), then -9.
vz_stop() {
  docker exec "$VZ_CONTAINER" bash -lc "pkill -f '[v]llm serve' || true
    for i in \$(seq 1 45); do pgrep -f '[v]llm serve|[E]ngineCore' >/dev/null || break; sleep 2; done
    pkill -9 -f '[v]llm serve|[E]ngineCore' 2>/dev/null || true; sleep 5"
}

# vz_serve_try <name> <model> <args...> -> serve + wait for health (VZ_HEALTH_S, default 1800 s: 80 GB load + compile).
# If it does not come up WITH prefix caching (hybrid/mamba models may not support it on a given nightly), retry once
# without it and say so in the log. Returns 1 if neither came up.
vz_serve_try() {
  local name="$1" model="$2"; shift 2
  vz_serve "$name" "$model" "$@" && vz_wait_health "${VZ_HEALTH_S:-1800}" && return 0
  if [ -n "${VZ_PREFIX-}" ]; then
    echo "[serve] $name did not come up with '${VZ_PREFIX}'; retrying WITHOUT prefix caching"
    cp "$VZ_OUT/${name}.server.log" "$VZ_OUT/${name}.server.prefixfail.log" 2>/dev/null || true
    vz_stop
    VZ_PREFIX="" vz_serve "$name" "$model" "$@" && vz_wait_health "${VZ_HEALTH_S:-1800}" && return 0
  fi
  return 1
}

# vz_py <script relative to bundle> <args...> -> run a bundle python client INSIDE the container (it talks to the
# server on 127.0.0.1:$VZ_PORT), killed after VZ_PY_TIMEOUT s (default 90 min). Output goes to the caller's log.
vz_py() {
  local script="$1"; shift
  docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && timeout ${VZ_PY_TIMEOUT:-5400} python3 $script --base http://127.0.0.1:$VZ_PORT $(printf '%q ' "$@")"
}

# vz_metrics <tag> -> snapshot the server's Prometheus metrics (prefix-cache hits, KV usage, preemptions).
vz_metrics() {
  docker exec "$VZ_CONTAINER" bash -lc "curl -s http://127.0.0.1:$VZ_PORT/metrics" > "$VZ_OUT/$1.metrics.txt" 2>/dev/null || true
}

# vz_pyc <script> <args...> -> like vz_py but WITHOUT --base (for scripts that are not HTTP clients).
vz_pyc() {
  local script="$1"; shift
  docker exec "$VZ_CONTAINER" bash -lc "cd $VZ_ROOT && timeout ${VZ_PY_TIMEOUT:-5400} python3 $script $(printf '%q ' "$@")"
}

# vz_bench1 <tag> <model> <in_len> <out_len> <conc> <n> -> one `vllm bench serve` point saved as $VZ_OUT/<tag>.json
vz_bench1() {
  # energy: a host-side power sampler runs during the bench (VZ_POWER=0 disables); power.py attach adds
  # power_avg_w / energy_j / j_per_out_tok to the result json. Never lets a power problem fail the bench.
  local pw=0 stop="$VZ_OUT/.$1.pstop"
  if [ "${VZ_POWER:-1}" = 1 ]; then rm -f "$stop"; python3 "$VZ_ROOT/common/power.py" sample "$VZ_OUT/$1.power.csv" "$stop" >/dev/null 2>&1 & pw=$!; fi
  docker exec "$VZ_CONTAINER" bash -lc \
    "timeout ${VZ_BENCH_TIMEOUT:-2400} vllm bench serve --model '$2' --host 127.0.0.1 --port $VZ_PORT \
       --dataset-name random --random-input-len $3 --random-output-len $4 --max-concurrency $5 --num-prompts $6 \
       --save-result --result-dir $VZ_OUT --result-filename $1.json" || echo "[bench] FAIL $1 (continuing)"
  if [ "$pw" != 0 ]; then touch "$stop"; wait "$pw" 2>/dev/null; rm -f "$stop"
    python3 "$VZ_ROOT/common/power.py" attach "$VZ_OUT/$1.json" "$VZ_OUT/$1.power.csv" 2>/dev/null || true; fi
}
