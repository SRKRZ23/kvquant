# 43c arrival-rate sweep, common random numbers (one seed, schedule scaled per rate) (ctx 131072, deadline TTFT <= 30.0 s, TPOT <= 100.0 ms)

| format | mean gap (s) | offered load (req/min) | correct | correct AND on time | missing | preemptions | peak KV usage | max waiting | stats lines |
|---|---|---|---|---|---|---|---|---|---|
| aiter_b1152 | 15 | 4.0 | 10/10 | 0/10 | 0 | 0 | 4.0% | 4 | 27 |
| aiter_b4608 | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.0% | 1 | 14 |
| aiter_bdefault | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.1% | 1 | 14 |
| aiter_bdefault-o512 | 15 | 4.0 | 10/10 | 10/10 | 0 | 0 | 9.3% | 1 | 14 |
| aiter_bdefault-s134 | 15 | 4.0 | 10/10 | 7/10 | 0 | 0 | 9.3% | 2 | 15 |
| aiter_bdefault-s135 | 15 | 4.0 | 10/10 | 2/10 | 0 | 0 | 21.6% | 3 | 11 |
| fp8_aiter | 60 | 1.0 | 10/10 | 10/10 | 0 | 0 | 1.5% | 0 | 18 |
| fp8_aiter | 30 | 2.0 | 10/10 | 9/10 | 0 | 0 | 1.7% | 0 | 15 |
| fp8_aiter | 15 | 4.0 | 10/10 | 8/10 | 0 | 0 | 1.9% | 0 | 13 |

VERDICT aiter_b1152: never all on time; aiter_b4608: never all on time; aiter_bdefault: never all on time; aiter_bdefault-o512: all on time down to a 15 s gap; aiter_bdefault-s134: never all on time; aiter_bdefault-s135: never all on time; fp8_aiter: all on time down to a 60 s gap
