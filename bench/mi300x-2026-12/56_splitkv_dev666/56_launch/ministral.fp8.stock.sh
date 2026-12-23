#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env VZ56_SPLIT=0 vllm serve mistralai/Ministral-8B-Instruct-2410 --port 8001 --max-model-len 20480 --kv-cache-dtype fp8 --attention-backend ROCM_ATTN > /shared-docker/65-amd-droplet-battery/results/56_ministral.fp8.stock.server.log 2>&1
