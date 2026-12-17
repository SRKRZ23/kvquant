# Attention backend isolation, Qwen3-Coder-Next-FP8 at 128K, one MI300X (2026-12-17)

Same image and build for every arm (vLLM `0.36.0rc1.dev217+g124544149`), only the flags change. 128K input,
256 output, one request at a time, 2 measured requests after a warm-up. Each arm is labeled by the kernel table vLLM
prints at startup (`45_<arm>.effective.txt`). Summary: `45_summary.md`.
