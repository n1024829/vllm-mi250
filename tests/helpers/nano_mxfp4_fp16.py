"""CPU Triton interpreter checks for the opt-in FP16 MXFP4 kernel."""

import os
from collections import Counter


def truncate_bf16_values(value):
    """The pinned CPU interpreter truncates FP32 on BF16 casts."""
    import torch

    return (value.contiguous().view(torch.int32) & -65536).view(torch.float32).bfloat16()


def run():
    import torch

    from tests.helpers import expert_arithmetic as shared
    from vllm_cdna2.models.mistral5_nano import mxfp4_fp16 as kernel
    from vllm_cdna2.models.mistral5_nano import mxfp4_fp16_cpu as cpu

    assert os.environ.get("TRITON_INTERPRET") == "1"
    torch.manual_seed(223)
    dispatch = Counter()

    # Full K reduction depths at complete tiles; two experts and two tokens.
    for name, k, n, repeat, rows in (("w1", 768, 64, 10, 2), ("w2", 4096, 64, 1, 2)):
        experts = 4
        ids = torch.tensor(
            [[1, 0, 2, 3, 1, 0, 2, 3, 1, 0], [3, 2, 0, 1, 3, 2, 0, 1, 3, 2]], dtype=torch.int32
        )
        routing = shared.align(ids, experts)
        raw = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8)
        raw[0, 0, :8] = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8)
        scales = torch.full((experts, n, k // 32), 127, dtype=torch.uint8)
        x = shared._dyadic(rows if repeat == 10 else rows * 10, k)
        out = torch.full((rows * 10, n), float("nan"), dtype=torch.bfloat16)
        project = kernel.projector(dispatch=dispatch)
        project(x, raw, scales, ids, out, "packed", repeat=repeat, routing=routing)
        expected = cpu.accumulate(
            x,
            raw,
            scales,
            rows * 10,
            n,
            routing,
            repeat,
        )
        assert torch.equal(out.view(torch.int16), truncate_bf16_values(expected).view(torch.int16)), (
            f"{name} interpreter mismatch"
        )
        assert torch.isfinite(out).all()

    # Scale boundary bytes with an impulse input make every group exact.
    n, k = 32, 32
    raw = torch.full((2, n, k // 2), 0x10, dtype=torch.uint8)
    scales = (
        torch.tensor(
            [0, 1, 2, 61, 124, 125, 126, 127, 128, 251, 252, 254, 255] + [127] * (n - 13),
            dtype=torch.uint8,
        )[None, :, None]
        .expand(2, n, 1)
        .contiguous()
    )
    ids = torch.tensor([[0, 1, 0, 1, 0, 1, 0, 1, 0, 1]], dtype=torch.int32)
    routing = shared.align(ids, 2)
    x = torch.zeros((1, k), dtype=torch.bfloat16)
    x[0, 0] = 1.0
    out = torch.full((10, n), float("nan"), dtype=torch.bfloat16)
    kernel.projector(dispatch=dispatch)(x, raw, scales, ids, out, "packed", repeat=10, routing=routing)
    expected = cpu.accumulate(x, raw, scales, 10, n, routing, 10)
    expected_bf = truncate_bf16_values(expected)
    finite = torch.isfinite(expected_bf)
    assert torch.equal(out[finite].view(torch.int16), expected_bf[finite].view(torch.int16))
    assert torch.equal(out.isnan(), expected_bf.isnan())
    assert out[0, 12].isnan() and torch.isfinite(out[:, :12]).all()
    assert dispatch == Counter({("fp16", 10): 2, ("fp16", 1): 1})


if __name__ == "__main__":
    run()
    print("ok")
