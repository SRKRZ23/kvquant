#!/usr/bin/env bash
export HF_HOME=/shared-docker/scratch/hf
exec env VZ56_SPLIT=0 vllm serve allenai/Olmo-3-7B-Instruct --port 8001 --max-model-len 20480 --attention-backend ROCM_ATTN > /shared-docker/65-amd-droplet-battery/results/56_olmo3.base.stock.server.log 2>&1
