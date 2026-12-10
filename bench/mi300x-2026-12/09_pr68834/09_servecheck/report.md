# servecheck report

| model | config | usable probes | failures by schedule | verdict |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | bf16 | 8 | none | REFERENCE |
| Qwen2.5-7B-Instruct | tq4 | 8 | cont_longer_t16 6, cont_longer_t300 7, cache_longer 8 | FAIL |
