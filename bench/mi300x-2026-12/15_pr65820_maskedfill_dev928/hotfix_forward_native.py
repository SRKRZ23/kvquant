"""Put the masked_fill form into PR #65820's forward_native (2026-12-14).

History: the PR's first version used a boolean gather + `if real_rows.numel() > 0` (breaks torch.compile). My 12-07
comment suggested a mask multiply, which the PR adopted at 59ce9a0. shangrilar then showed (12-14) that NaN * 0 and
Inf * 0 are NaN, so a non-finite padding row poisons the scale. The fix that is expected to land is masked_fill
(static shape, compile-safe, bit-selects 0.0). This script rewrites whichever form the checked-out tree has into the
masked_fill form and prints which one it found, so the run tests the version that will be merged.
usage: python3 hotfix_forward_native.py <path to vllm/model_executor/layers/quantization/input_quant_fp8.py>
"""
import sys

p = sys.argv[1]
s = open(p).read()
IND = " " * 20
NEW = (
    f"{IND}rows = x.reshape(num_tokens, x.shape[-1])\n"
    f"{IND}x_max = (\n"
    f"{IND}    rows.masked_fill(row_is_padding.unsqueeze(-1), 0.0)\n"
    f"{IND}    .abs()\n"
    f"{IND}    .max()\n"
    f"{IND}    .unsqueeze(-1)\n"
    f"{IND}    .to(torch.float32)\n"
    f"{IND})\n"
)
MULT = (
    f"{IND}rows = x.reshape(num_tokens, x.shape[-1])\n"
    f"{IND}keep = (~row_is_padding).to(rows.dtype).unsqueeze(-1)\n"
    f"{IND}x_max = (rows * keep).abs().max().unsqueeze(-1).to(torch.float32)\n"
)
GATHER = (
    f"{IND}rows = x.reshape(num_tokens, x.shape[-1])\n"
    f"{IND}real_rows = rows[~row_is_padding]\n"
    f"{IND}amax = (\n"
    f"{IND}    real_rows.abs().amax()\n"
    f"{IND}    if real_rows.numel() > 0\n"
    f"{IND}    else x.new_zeros(())\n"
    f"{IND})\n"
    f"{IND}x_max = amax.to(torch.float32).reshape(1)\n"
)
if "masked_fill(row_is_padding" in s:
    print("FORM masked_fill already in the PR tree, nothing to change")
    sys.exit(0)
for name, old in (("mask_multiply", MULT), ("bool_gather", GATHER)):
    n = s.count(old)
    if n == 1:
        open(p, "w").write(s.replace(old, NEW))
        print(f"FORM {name} found -> rewritten to masked_fill")
        sys.exit(0)
print("HOTFIX anchor not found (PR changed?) -> tree left as is")
sys.exit(2)
