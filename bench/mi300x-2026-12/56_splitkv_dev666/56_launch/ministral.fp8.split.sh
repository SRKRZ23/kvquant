#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env VZ56_SPLIT=1 VZ56_RULE=/shared-docker/65-amd-droplet-battery/results/56_rule.json vllm serve mistralai/Ministral-8B-Instruct-2410 --port 8001 --max-model-len 20480 --kv-cache-dtype fp8 --attention-backend ROCM_ATTN > /shared-docker/65-amd-droplet-battery/results/56_ministral.fp8.split.server.log 2>&1
