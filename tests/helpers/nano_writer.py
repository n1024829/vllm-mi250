"""Interpreter parity of the fused residual writer against ordered_fp32.write."""

import torch

from vllm_cdna2.models.mistral5_nano import ordered_fp32
from vllm_cdna2.models.mistral5_nano import ordered_writer as writer


def truncate(x):
    # The pinned interpreter truncates BF16 stores; device acceptance requires RNE.
    return (x.contiguous().view(torch.int32) & -65536).view(torch.float32).bfloat16()


def run(streams, update, gains):
    out = torch.empty_like(streams, memory_format=torch.contiguous_format)
    expanded = streams.stride(1) == 0 and streams[:, 0].is_contiguous()
    writer.residual_write[(len(streams), 12)](
        streams, update, gains, out, BLOCK=256, EXPANDED=expanded, **writer.OPTIONS
    )
    write, retain = gains
    reference = streams.float() * retain[:, None] + update.float().unsqueeze(-2) * write[:, None]
    expected = ordered_fp32.write(streams, update, gains)
    assert torch.equal(expected, reference.bfloat16())
    assert torch.equal(out.view(torch.int16), truncate(reference).view(torch.int16))


gen = torch.Generator().manual_seed(2582)
gains = torch.rand((2, 3), generator=gen, dtype=torch.float32)
# Exercise write/retain rounding near cancellation.
base = torch.randn((2, 3, 3072), generator=gen).bfloat16()
expanded = base[:1, :1, :].expand(-1, 3, -1)
update = torch.randn((2, 3072), generator=gen).bfloat16()
run(base, update, gains)
run(expanded, update[:1], gains)
run(base, update.float(), gains)
run(expanded, update[:1].float(), gains)
# Exact boundary/cancellation patterns.
streams = torch.zeros((1, 3, 3072), dtype=torch.bfloat16)
streams[0, 0, 0] = 1.0
streams[0, 1, 0] = -1.0
streams[0, 2, 0] = 2.0**-8
upd = torch.zeros((1, 3072), dtype=torch.float32)
upd[0, 0] = 1.0
g = torch.tensor([[0.5, 0.25, 0.5], [0.5, 0.5, 0.5]])
run(streams, upd, g)
# Expanded first layer path.
expanded_streams = base[:1, :1, :].expand(-1, 3, -1)
run(expanded_streams, update[:1], gains)
run(base[:1, :1, :].expand(-1, 3, -1), torch.ones((1, 3072), dtype=torch.float32) * 2.0, g)
