# 43b arrival-rate sweep, common random numbers (one seed, schedule scaled per rate) (ctx 131072, deadline TTFT <= 30.0 s, TPOT <= 100.0 ms)

| format | mean gap (s) | offered load (req/min) | correct | correct AND on time | missing | preemptions | peak KV usage | max waiting | stats lines |
|---|---|---|---|---|---|---|---|---|---|
| auto_aiter | 60 | 1.0 | 10/10 | 9/10 | 0 | 0 | 6.5% | 0 | 19 |
| auto_aiter | 30 | 2.0 | 10/10 | 9/10 | 0 | 0 | 4.1% | 0 | 17 |
| auto_aiter | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.5% | 1 | 14 |
| fp8 | 60 | 1.0 | 10/10 | 0/10 | 0 | 0 | 3.3% | 0 | 33 |
| fp8 | 30 | 2.0 | 10/10 | 0/10 | 0 | 0 | 6.5% | 1 | 31 |
| fp8 | 15 | 4.0 | 10/10 | 0/10 | 0 | 0 | 14.4% | 4 | 32 |
| turboquant_4bit_nc | 60 | 1.0 | 10/10 | 9/10 | 0 | 0 | 1.7% | 0 | 18 |
| turboquant_4bit_nc | 30 | 2.0 | 10/10 | 9/10 | 0 | 0 | 1.7% | 0 | 18 |
| turboquant_4bit_nc | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 1.7% | 1 | 14 |

VERDICT auto_aiter: never all on time; fp8: never all on time; turboquant_4bit_nc: never all on time
