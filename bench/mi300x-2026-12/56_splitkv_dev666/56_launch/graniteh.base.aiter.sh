#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env  vllm serve ibm-granite/granite-4.0-h-tiny --port 8001 --max-model-len 20480 --attention-backend ROCM_AITER_UNIFIED_ATTN > /shared-docker/65-amd-droplet-battery/results/56_graniteh.base.aiter.server.log 2>&1
