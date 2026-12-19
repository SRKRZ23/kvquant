# 49: ROCm attention fast-path census, vLLM (2026-12-18)

vLLM 0.36.0rc1.dev355+gbbeefbde4 on one MI300X (gfx942). 10 models x configs {default, fp8 KV, fp8 KV + skip layer 0,
`--block-size 64`, ngram spec decode} x backends {auto, ROCM_ATTN, ROCM_AITER_UNIFIED_ATTN, TRITON_ATTN, AITER env},
83 cells. Per cell: TPOT at 16K x1 and 2K x32, GSM8K (250, greedy, zero-shot chat), KV capacity from the log, board
power sampled from amdgpu hwmon (J per output token). A logging patch (see `51_fastpath_guard_dev355`) was applied so
every Triton fallback logs its reason.

Result: in 11 groups the default pick (ROCM_ATTN) is at least 1.25x slower than the best backend (up to 8.61x,
Ministral-8B with fp8 KV); in every one of them the ROCM_ATTN HIP kernel is skipped. Summary: `49_summary.md`; all cells:
`49_census.csv`, `49_census.html`; findings: `49_findings.json`. One cell failed to serve: gpt-oss-20b on ROCM_ATTN,
which vLLM refuses by design ("attention sinks not supported").
