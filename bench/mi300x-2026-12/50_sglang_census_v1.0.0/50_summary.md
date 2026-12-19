# ROCm Fast-Path Census, SGLang bash: /opt/venv/lib/python3.12/site-packages/torch/lib/libtinfo.so.6: no version information available (required by bash)
1.0.0.dev20261215+gbad1dc8b9e on MI300X

| cell | picked | TPOT 16K x1 ms | GSM8K | warnings (first) |
|---|---|---|---|---|
| gptoss.aiter | - | FAILED | - | - |
| gptoss.default | - | FAILED | - | - |
| gptoss.triton | - | FAILED | - | - |
| graniteh.aiter | - | 4.66 | 0.884 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| graniteh.default | - | 4.65 | 0.884 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| graniteh.triton | - | 4.83 | 0.868 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| ministral.aiter | - | 6.66 | 0.892 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| ministral.default | - | 6.70 | 0.904 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| ministral.triton | - | FAILED | - | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| olmo3.aiter | - | FAILED | - | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| olmo3.default | - | 12.19 | 0.948 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| olmo3.triton | - | 12.18 | 0.936 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| phi3mini.aiter | - | 3.76 | 0.004 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| phi3mini.default | - | 3.77 | 0.004 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| phi3mini.triton | - | 5.36 | 0.884 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| qwen25.aiter | - | 5.61 | 0.904 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| qwen25.default | - | 5.61 | 0.920 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| qwen25.triton | - | 6.94 | 0.920 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| qwen3.aiter | - | 6.71 | 0.960 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| qwen3.default | - | 6.69 | 0.960 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |
| qwen3.triton | - | 8.08 | 0.952 | /opt/venv/lib/python3.12/site-packages/apex/transformer/functional/fused_rope.py:49: UserWarning: Aiter backend is selec |

## Default backend slower than an alternative (>= 1.25x)

- none

## Same model, same client: vLLM (49, auto) vs SGLang (default)

| model | vLLM TPOT ms | SGLang TPOT ms | vLLM / SGLang |
|---|---|---|---|
| ibm-granite/granite-4.0-h-tiny | 7.40 | 4.65 | 1.59x |
| mistralai/Ministral-8B-Instruct-2410 | 35.87 | 6.70 | 5.36x |
| allenai/Olmo-3-7B-Instruct | 12.11 | 12.19 | 0.99x |
| microsoft/Phi-3-mini-4k-instruct | 8.04 | 3.77 | 2.13x |
| Qwen/Qwen2.5-7B-Instruct | 4.52 | 5.61 | 0.81x |
| Qwen/Qwen3-8B | 5.47 | 6.69 | 0.82x |

VERDICT 50: 21 SGLang cells, 5 failed to serve, 0 slow defaults
