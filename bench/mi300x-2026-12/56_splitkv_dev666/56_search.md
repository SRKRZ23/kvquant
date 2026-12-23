# 56 kernel search (AMD Instinct MI300X VF, 304 CUs)

Rule: segments = pow2(round(1.5 x CUs / (seqs x kv_heads))), 1 when that is <= 1.5; fit_ok=True. Configs that failed the correctness check (max abs err >= 3e-2 vs stock): 0.

| shape | stock ms | best split ms | best config | x best | rule segments | rule ms | x rule |
|---|---:|---:|---|---:|---:|---:|---:|
| ministral.fp8|b1|ctx2048 | 0.3184 | 0.0730 | s=32 t=32 w=4 st=2 | 4.36 | 64 | 0.0750 | 4.25 |
| ministral.fp8|b16|ctx2048 | 0.3171 | 0.0680 | s=32 t=16 w=4 st=2 | 4.66 | 4 | 0.0768 | 4.13 |
| ministral.fp8|b64|ctx2048 | 0.3795 | 0.1963 | s=16 t=16 w=2 st=1 | 1.93 | 1 | 0.3795 | 1.00 |
| ministral.fp8|b1|ctx16384 | 1.8469 | 0.0725 | s=64 t=32 w=4 st=1 | 25.46 | 64 | 0.0772 | 23.93 |
| ministral.fp8|b16|ctx16384 | 1.9736 | 0.3535 | s=64 t=16 w=2 st=1 | 5.58 | 4 | 0.5276 | 3.74 |
| ministral.fp8|b64|ctx16384 | 2.3628 | 1.2792 | s=32 t=16 w=2 st=1 | 1.85 | 1 | 2.3628 | 1.00 |
| ministral.base|b1|ctx2048 | 0.2729 | 0.0740 | s=16 t=32 w=8 st=1 | 3.69 | 64 | 0.0805 | 3.39 |
| ministral.base|b16|ctx2048 | 0.3085 | 0.0820 | s=32 t=32 w=4 st=1 | 3.76 | 4 | 0.0833 | 3.71 |
| ministral.base|b64|ctx2048 | 0.3214 | 0.2053 | s=2 t=32 w=2 st=1 | 1.57 | 1 | 0.3214 | 1.00 |
| ministral.base|b1|ctx16384 | 1.5930 | 0.0613 | s=64 t=32 w=4 st=1 | 25.99 | 64 | 0.0666 | 23.91 |
| ministral.base|b16|ctx16384 | 1.7401 | 0.3822 | s=64 t=32 w=2 st=1 | 4.55 | 4 | 0.4670 | 3.73 |
| ministral.base|b64|ctx16384 | 1.9026 | 1.7073 | s=32 t=16 w=2 st=1 | 1.11 | 1 | 1.9026 | 1.00 |
| qwen3.bs64|b1|ctx2048 | 0.2060 | 0.0750 | s=16 t=16 w=8 st=1 | 2.75 | 64 | 0.0767 | 2.68 |
| qwen3.bs64|b16|ctx2048 | 0.2245 | 0.0811 | s=32 t=16 w=2 st=1 | 2.77 | 4 | 0.0833 | 2.69 |
| qwen3.bs64|b64|ctx2048 | 0.2841 | 0.2162 | s=2 t=32 w=2 st=1 | 1.31 | 1 | 0.2841 | 1.00 |
| qwen3.bs64|b1|ctx16384 | 1.0448 | 0.0646 | s=64 t=64 w=4 st=2 | 16.18 | 64 | 0.0761 | 13.73 |
| qwen3.bs64|b16|ctx16384 | 1.1007 | 0.3920 | s=64 t=32 w=2 st=1 | 2.81 | 4 | 0.4567 | 2.41 |
| qwen3.bs64|b64|ctx16384 | 2.2721 | 1.7907 | s=16 t=16 w=2 st=1 | 1.27 | 1 | 2.2721 | 1.00 |
| qwen25.bs64|b1|ctx2048 | 0.2051 | 0.0745 | s=16 t=16 w=8 st=1 | 2.75 | 64 | 0.0761 | 2.69 |
| qwen25.bs64|b16|ctx2048 | 0.2122 | 0.0631 | s=32 t=32 w=2 st=1 | 3.36 | 8 | 0.0661 | 3.21 |
| qwen25.bs64|b64|ctx2048 | 0.2284 | 0.1247 | s=2 t=64 w=4 st=1 | 1.83 | 2 | 0.1271 | 1.80 |
| qwen25.bs64|b1|ctx16384 | 1.0369 | 0.0721 | s=64 t=32 w=4 st=2 | 14.38 | 64 | 0.0723 | 14.34 |
| qwen25.bs64|b16|ctx16384 | 1.1010 | 0.2190 | s=16 t=32 w=2 st=1 | 5.03 | 8 | 0.2401 | 4.59 |
| qwen25.bs64|b64|ctx16384 | 1.1225 | 0.7555 | s=32 t=64 w=2 st=1 | 1.49 | 2 | 0.9379 | 1.20 |
| phi3mini.base|b1|ctx1024 | 0.1778 | 0.0738 | s=16 t=32 w=4 st=2 | 2.41 | 16 | 0.0745 | 2.39 |
| phi3mini.base|b16|ctx1024 | 0.2022 | 0.0984 | s=4 t=16 w=2 st=1 | 2.05 | 1 | 0.2022 | 1.00 |
| phi3mini.base|b64|ctx1024 | 0.3965 | 0.3059 | s=4 t=16 w=2 st=1 | 1.30 | 1 | 0.3965 | 1.00 |
| phi3mini.base|b1|ctx3584 | 0.2695 | 0.0743 | s=8 t=16 w=4 st=1 | 3.63 | 16 | 0.0749 | 3.60 |
| phi3mini.base|b16|ctx3584 | 0.3178 | 0.1687 | s=4 t=16 w=2 st=1 | 1.88 | 1 | 0.3178 | 1.00 |
| phi3mini.base|b64|ctx3584 | 0.7661 | 0.5874 | s=4 t=32 w=2 st=1 | 1.30 | 1 | 0.7661 | 1.00 |
| phi2.base|b1|ctx1024 | 0.1739 | 0.0740 | s=16 t=16 w=8 st=1 | 2.35 | 16 | 0.0765 | 2.27 |
| phi2.base|b16|ctx1024 | 0.2017 | 0.0900 | s=4 t=16 w=2 st=1 | 2.24 | 1 | 0.2017 | 1.00 |
| phi2.base|b64|ctx1024 | 0.3664 | 0.2784 | s=4 t=32 w=2 st=1 | 1.32 | 1 | 0.3664 | 1.00 |
| phi2.base|b1|ctx1920 | 0.2553 | 0.0735 | s=16 t=16 w=2 st=1 | 3.47 | 16 | 0.0735 | 3.47 |
| phi2.base|b16|ctx1920 | 0.2934 | 0.1408 | s=4 t=16 w=2 st=1 | 2.08 | 1 | 0.2934 | 1.00 |
| phi2.base|b64|ctx1920 | 0.6286 | 0.4785 | s=8 t=32 w=2 st=1 | 1.31 | 1 | 0.6286 | 1.00 |
| olmo3.base|b1|ctx2048 | 0.2759 | 0.0708 | s=16 t=32 w=4 st=2 | 3.90 | 16 | 0.0723 | 3.81 |
| olmo3.base|b16|ctx2048 | 0.3156 | 0.2025 | s=16 t=16 w=2 st=1 | 1.56 | 1 | 0.3156 | 1.00 |
| olmo3.base|b64|ctx2048 | 0.8506 | 0.6914 | s=4 t=16 w=2 st=1 | 1.23 | 1 | 0.8506 | 1.00 |
| olmo3.base|b1|ctx16384 | 0.4895 | 0.0694 | s=64 t=64 w=4 st=1 | 7.05 | 16 | 0.0734 | 6.66 |
| olmo3.base|b16|ctx16384 | 0.5349 | 0.4323 | s=8 t=16 w=2 st=1 | 1.24 | 1 | 0.5349 | 1.00 |
| olmo3.base|b64|ctx16384 | 1.6077 | 1.6912 | s=4 t=16 w=2 st=1 | 0.95 | 1 | 1.6077 | 1.00 |
| graniteh.base|b1|ctx2048 | 0.2441 | 0.0745 | s=64 t=16 w=2 st=1 | 3.27 | 64 | 0.0745 | 3.27 |
| graniteh.base|b16|ctx2048 | 0.2509 | 0.0641 | s=16 t=64 w=4 st=1 | 3.91 | 8 | 0.0650 | 3.86 |
| graniteh.base|b64|ctx2048 | 0.2642 | 0.1263 | s=2 t=32 w=4 st=1 | 2.09 | 2 | 0.1263 | 2.09 |
| graniteh.base|b1|ctx16384 | 1.3682 | 0.0704 | s=64 t=32 w=4 st=1 | 19.45 | 64 | 0.0895 | 15.29 |
| graniteh.base|b16|ctx16384 | 1.3971 | 0.2276 | s=16 t=32 w=2 st=1 | 6.14 | 8 | 0.2434 | 5.74 |
| graniteh.base|b64|ctx16384 | 1.4388 | 0.7890 | s=32 t=32 w=2 st=1 | 1.82 | 2 | 0.9559 | 1.51 |
| graniteh.fp8|b1|ctx2048 | 0.2725 | 0.0745 | s=8 t=32 w=4 st=2 | 3.66 | 64 | 0.0779 | 3.50 |
| graniteh.fp8|b16|ctx2048 | 0.2855 | 0.0726 | s=64 t=16 w=2 st=1 | 3.93 | 8 | 0.0751 | 3.80 |
| graniteh.fp8|b64|ctx2048 | 0.2923 | 0.1173 | s=16 t=16 w=2 st=1 | 2.49 | 2 | 0.1455 | 2.01 |
| graniteh.fp8|b1|ctx16384 | 1.5694 | 0.0757 | s=64 t=32 w=4 st=1 | 20.72 | 64 | 0.0817 | 19.21 |
| graniteh.fp8|b16|ctx16384 | 1.5920 | 0.2114 | s=64 t=32 w=2 st=1 | 7.53 | 8 | 0.2744 | 5.80 |
| graniteh.fp8|b64|ctx16384 | 1.6436 | 0.7127 | s=32 t=32 w=2 st=1 | 2.31 | 2 | 1.0371 | 1.58 |

Rule fit (geomean and worst time vs stock over all shapes, per candidate k):

- k=0.5: geomean 0.5271, worst 1.0
- k=1: geomean 0.4383, worst 1.0
- k=1.5: geomean 0.3886, worst 1.0
- k=2: geomean 0.3886, worst 1.0
- k=3: geomean 0.3567, worst 1.065
- k=4: geomean 0.3567, worst 1.065
- k=6: geomean inf, worst inf
- k=8: geomean inf, worst inf

VERDICT search: rule speedup vs stock kernel geomean x2.57, max x23.93, min x1.00 over 54 shapes
