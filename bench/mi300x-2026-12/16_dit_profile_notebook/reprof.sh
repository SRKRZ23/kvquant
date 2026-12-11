#!/bin/bash
cd /workspace; mkdir -p out16b/img
{
echo "== reprof Wan $(date -u +%H:%M)"
timeout 900 python3 dit_bench.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --kind video --steps 20 --height 480 --width 832 --frames 33 --backends native --no-compile --out out16b/16_wan13b_prof.json --imgdir out16b/img || echo "wan reprof failed"
echo "== reprof Qwen $(date -u +%H:%M)"
timeout 900 python3 dit_bench.py --model Qwen/Qwen-Image --kind image --steps 12 --height 1024 --width 1024 --backends native --no-compile --out out16b/16_qwen_prof.json --imgdir out16b/img || echo "qwen reprof failed"
echo "REPROF_DONE $(date -u +%H:%M)"
} > out16b/reprof.log 2>&1
