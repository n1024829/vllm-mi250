"""Compare the actual scalar and prepared scorers on CPU (interpreter) or MI210."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.ops import launch_index, prepare_index
from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged, page_bytes


def check_scores(device):
    rng = torch.Generator().manual_seed(469)
    # Include signed zero, the scale floor, E4M3 ties, and unequal head scales.
    source = torch.randn(5, 4, 256, generator=rng).bfloat16()
    iq = source[:, :, ::2]
    iq[0, 0].zero_()
    iq[0, 0, 1] = -0.0
    iq[0, 1].mul_(1e-14)
    iq[0, 2, :6] = torch.tensor([448, 1.0625, 1.1875, 2**-10, -(2**-9), -448])
    iq[0, 3].mul_(128)
    codes, scales = cpu.fp8_groups(iq, 128, 1e-10)
    q = source.to(device)[:, :, ::2]
    packed = prepare_index(q)
    assert torch.equal(packed[:, :512].cpu(), codes.view(torch.uint8).flatten(1))
    assert torch.equal(packed[:, 512:].view(torch.float32).cpu(), scales.squeeze(-1))
    assert packed[0, 1] == 128

    pages = Paged(torch.zeros(17, 256, page_bytes(False), dtype=torch.uint8, device=device), False)
    pages.keys.copy_(torch.randn(pages.keys.shape, generator=rng).to(cpu.FP8).view(torch.uint8))
    pages.scales.copy_(torch.rand(pages.scales.shape, generator=rng))
    saved = pages.cache.clone()
    coeff = torch.randn(5, 4, generator=rng).bfloat16().to(device)
    req = torch.tensor([0, 0, 0, 0, -1], dtype=torch.int32, device=device)
    ends = torch.tensor([2048, 2049, 4095, 4096, 0], dtype=torch.int32, device=device)
    table = torch.arange(16, 0, -1, dtype=torch.int32, device=device).reshape(1, -1)
    # Bound interpreter work to the tiles around each boundary. Score all keys on device.
    windows = [(2040, 16), (4080, 16)] if device == "cpu" else [(0, 4096)]
    for start, width in windows:
        expected = torch.empty(5, width, device=device)
        actual = torch.empty_like(expected)
        launch_index(pages.cache, q.contiguous(), coeff, table, req, ends, expected, start, 256, False)
        launch_index(pages.cache, packed, coeff, table, req, ends, actual, start, 256, False, prepared=True)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        live = torch.arange(start, start + width, device=device) < ends[:, None]
        assert actual[live].isfinite().all() and actual[~live].isneginf().all()
        assert actual[2:4][live[2:4]].abs().sum() > 0
    assert torch.equal(pages.cache, saved)
    slots = table[0, (ends.long() - 1) // 256] * 256 + (ends.long() - 1) % 256
    return pages, Batch(table, slots.masked_fill(req < 0, -1), req, ends, 4096), q, coeff


if __name__ == "__main__":
    check_scores("cpu")
