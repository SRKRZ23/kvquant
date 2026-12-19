# 50: SGLang census on MI300X (2026-12-18)

`lmsysorg/sglang-rocm:v1.0.0-rocm724-mi30x-20261215` (SGLang 1.0.0.dev20261215+gbad1dc8b9e), one MI300X. 7 models x
attention backend {default, aiter, triton}: TPOT at 16K x1 (4K for Phi-3-mini) and GSM8K (250, greedy, zero-shot chat).
The server was bound to 127.0.0.1, so TPOT was measured with a small stdlib client inside the SGLang container
(`scripts/tpot_client.py`, marked `client: stdlib` in each `*.cell.json`), not with `vllm bench serve`.

Notable: Phi-3-mini-4k-instruct returns incoherent text on the default (aiter) and aiter backends, GSM8K 0.004, and
0.884 on triton (`50_phi3mini.*_gsm.json` has per-question correctness and three sample answers). gpt-oss-20b did not serve on any backend; Ministral-8B on
triton and OLMo-3-7B on aiter did not serve (see `*.server.log`). Summary: `50_summary.md` (its first line carries a
harmless shell warning from the image).
