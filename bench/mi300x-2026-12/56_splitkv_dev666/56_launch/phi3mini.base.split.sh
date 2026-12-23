#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env VZ56_SPLIT=1 VZ56_RULE=/shared-docker/65-amd-droplet-battery/results/56_rule.json vllm serve microsoft/Phi-3-mini-4k-instruct --port 8001 --max-model-len 4096 --attention-backend ROCM_ATTN > /shared-docker/65-amd-droplet-battery/results/56_phi3mini.base.split.server.log 2>&1
