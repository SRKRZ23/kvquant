# 57 SGLang recheck for sgl-project/sglang#59561 (sglang 1.0.1)

| arm | GSM8K | answers | incoherent (heuristic) | first answer (start) |
|---|---:|---:|---:|---|
| phi3mini.aiter | 0.016 | 250 | 87 |  Let's break down the problem:       The first two commas are on this one.      /Third-per |
| phi3mini.triton | 0.864 | 250 | 17 |  Let's break down the problem step by step:  1. Janet's ducks lay 16 eggs per day. 2. She  |
| phi3mini.aiter_nograph | 0.004 | 250 | 90 |  Let's calculate the number of eggs Janet eats first.          Janet's ducks: Let's create |
| phi2.aiter | 0.020 | 250 | 235 |   <url_end>  Topic: <finance and economy>  Rewritten Paragraph:  Janet's family owns a far |
| phi2.triton | 0.056 | 250 | 204 |   <INST> Answer: Janet makes $32 every day at the farmers' market. </INST>  <INST> Exercis |
| qwen25.aiter | 0.920 | 250 | 5 | Let's break down the problem step by step:  1. **Calculate the total number of eggs laid p |

Curl from the issue, phi3mini.aiter:
```
 Janet has 16 ducks that lay 14 large eggs, so she would be asked to sell 14 eggs.





At the farmers' market, she sells 13 eggs and 11 chickens,
+
-0.03
-6.5
+13.15,
- scoopscrap.com/user_20000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
```

Curl from the issue, phi3mini.triton:
```
 Janet's ducks lay 16 eggs per day.
She eats 3 eggs for breakfast every morning, so she has 16 - 3 = 13 eggs left.
She bakes muffins with 4 eggs, so she has 13 - 4 = 9 eggs left.
She sells the remaining 9 eggs at the farmers' market for $2 per egg.
So, she makes 9 * $2 = $18 every day at the farmers' market.

```

VERDICT: Phi-3-mini aiter 0.016 vs triton 0.864 on 1.0.1 -> STILL BROKEN; aiter no-graph 0.004, phi-2 aiter/triton 0.02/0.056, qwen2.5 aiter 0.92
