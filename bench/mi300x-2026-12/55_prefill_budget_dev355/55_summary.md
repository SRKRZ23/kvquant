# 55 arrival-rate sweep, common random numbers (one seed, schedule scaled per rate) (ctx 131072, deadline TTFT <= 30.0 s, TPOT <= 100.0 ms)

| format | mean gap (s) | offered load (req/min) | correct | correct AND on time | missing | preemptions | peak KV usage | max waiting | stats lines |
|---|---|---|---|---|---|---|---|---|---|
| async_b2304 | 15 | 4.0 | 10/10 | 2/10 | 0 | 0 | 5.5% | 1 | 17 |
| async_bdefault | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.5% | 1 | 14 |
| b2304 | 15 | 4.0 | 10/10 | 2/10 | 0 | 0 | 5.8% | 1 | 18 |
| bdefault | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.1% | 0 | 14 |
| fp8_lpt4608 | 15 | 4.0 | 10/10 | 7/10 | 0 | 0 | 2.9% | 0 | 13 |
| lpt2304 | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.1% | 0 | 15 |
| lpt4608 | 15 | 4.0 | 10/10 | 6/10 | 0 | 0 | 6.0% | 0 | 14 |

VERDICT async_b2304: never all on time; async_bdefault: never all on time; b2304: never all on time; bdefault: never all on time; fp8_lpt4608: never all on time; lpt2304: never all on time; lpt4608: never all on time
