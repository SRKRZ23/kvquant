#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env  vllm serve Qwen/Qwen3-8B --port 8001 --max-model-len 20480 --block-size 64 --attention-backend ROCM_AITER_UNIFIED_ATTN > /shared-docker/65-amd-droplet-battery/results/56_qwen3.bs64.aiter.server.log 2>&1
