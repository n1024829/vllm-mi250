"""Numerical checks before replacing Mini's activation or dispatch adapters."""

from types import SimpleNamespace

import torch


def test_mini_activation_lookup_matches_smooth_caps():
    from vllm_cdna2.models.inkling2.backend.ops import cdna2
    from vllm_cdna2.models.inkling2_mini import fusion_ops

    assert cdna2.fusion is fusion_ops
    assert cdna2._mini_activation is fusion_ops._mini_activation
    table = fusion_ops.activation_table("cpu")
    bits = torch.arange(65536, dtype=torch.int32)
    raw = bits.to(torch.int16).view(torch.bfloat16).float()
    finite = raw.isfinite()
    gate = 4 * (raw / 4).tanh() * raw.sigmoid()
    up = 25 * (raw / 25).tanh()
    expected = torch.stack((gate, up))
    assert torch.equal(table[:, finite].view(torch.int32), expected[:, finite].view(torch.int32))


def test_upstream_clamp_is_not_a_drop_in_replacement():
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    from vllm_cdna2.models.inkling2_mini.fusion_ops import activation_table

    # Supply the same gate and up values in the layout each operator expects.
    pairs = torch.tensor([[4, 2], [8, 25], [-3, -9]], dtype=torch.bfloat16)
    indices = pairs.view(torch.int16).long() & 65535
    table = activation_table("cpu")
    actual = (table[0, indices[:, 0]] * table[1, indices[:, 1]]).bfloat16()
    options = SimpleNamespace(swiglu_limit=4.0, alpha=1.0, beta=0.0)
    upstream = SiluAndMulWithClamp.forward_native(options, pairs.float())
    assert (actual != upstream.flatten().bfloat16()).all()
