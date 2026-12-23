#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env VZ56_SPLIT=1 VZ56_RULE=/shared-docker/65-amd-droplet-battery/results/56_rule.json vllm serve Qwen/Qwen3-8B --port 8001 --max-model-len 20480 --block-size 64 --attention-backend ROCM_ATTN > /shared-docker/65-amd-droplet-battery/results/56_qwen3.bs64.split.server.log 2>&1
