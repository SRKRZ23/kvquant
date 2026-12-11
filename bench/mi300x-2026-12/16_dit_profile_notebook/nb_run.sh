#!/usr/bin/env bash
# Idea 16 on a FREE AMD One-Click notebook (MI300X). Run in the Jupyter terminal, in the folder with dit_bench.py:
#   bash nb_run.sh            -> Wan2.1-T2V-1.3B first (~20-45 min), then Qwen-Image (~30-50 min)
#   MODELS=wan bash nb_run.sh -> only Wan (fast variant)
# Detached: survives closing the browser tab. Watch: tail -f out16/run.log
set -u
cd "$(dirname "$0")"; mkdir -p out16/img
if [ -z "${INNER:-}" ]; then INNER=1 setsid nohup bash "$0" > out16/run.log 2>&1 < /dev/null & echo "started, tail -f out16/run.log"; exit 0; fi
export PYTHONUNBUFFERED=1 VZ_OUT=out16
echo "GPU: $(rocminfo 2>/dev/null | grep -m1 -o 'gfx[0-9a-f]*')"
pip install --break-system-packages -q "diffusers==0.43.0" kernels ftfy accelerate || echo "pip had errors"
python3 -c 'import torch, diffusers, transformers; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "diffusers", diffusers.__version__, "transformers", transformers.__version__)'
F=()
if [ "${MODELS:-all}" != "qwen" ]; then
  echo "===== Wan2.1-T2V-1.3B $(date -u +%H:%M) ====="
  timeout 2700 python3 dit_bench.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --kind video --steps 20 \
    --height 480 --width 832 --frames 33 --out out16/16_wan13b.json --imgdir out16/img || echo "Wan failed/timed out"
  F+=(out16/16_wan13b.json)
fi
if [ "${MODELS:-all}" != "wan" ]; then
  echo "===== Qwen-Image $(date -u +%H:%M) ====="
  timeout 3000 python3 dit_bench.py --model Qwen/Qwen-Image --kind image --steps 12 \
    --height 1024 --width 1024 --out out16/16_qwenimage.json --imgdir out16/img || echo "Qwen-Image failed/timed out"
  F+=(out16/16_qwenimage.json)
fi
python3 dit_bench.py --summarize "${F[@]}" > out16/16_summary.md; cat out16/16_summary.md
tar czf out16_results.tgz out16 && echo "DIT16_DONE -> download out16_results.tgz"
