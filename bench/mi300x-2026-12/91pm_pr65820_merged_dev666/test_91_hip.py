# Extra gfx942 test for vllm#65820 (not part of the PR): the PR's own test covers forward_native and forward_cuda;
# this one drives forward_hip with the AITER per-tensor branch on and off and checks the dequantized real rows.
import pytest
import torch

from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape, get_fp8_min_max
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")


@pytest.mark.parametrize("aiter", [False, True])
@torch.inference_mode()
def test_hip_per_tensor_ignores_padding_rows(default_vllm_config, monkeypatch, aiter) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if aiter else "0")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
    rocm_aiter_ops.refresh_env_variables()
    try:
        x = torch.ones(8, 1024, dtype=torch.bfloat16, device="cuda")
        x[:3] = float("inf")
        is_padding = torch.arange(8, device="cuda") < 3
        quant = QuantFP8(static=False, group_shape=GroupShape.PER_TENSOR)
        assert bool(quant.use_aiter) == aiter, f"effective use_aiter={quant.use_aiter}, wanted {aiter}"
        with set_forward_context(None, default_vllm_config, is_padding=is_padding):
            out, scale = quant.forward_hip(x)
        assert scale.item() == pytest.approx(1 / get_fp8_min_max()[1])
        deq = out[3:].float() * scale.float()
        assert torch.allclose(deq, torch.ones_like(deq), rtol=0.07), f"real rows dequantize to {deq.flatten()[:4]}"
    finally:
        monkeypatch.delenv("VLLM_ROCM_USE_AITER", raising=False)
        rocm_aiter_ops.refresh_env_variables()
