"""CPU Triton interpreter: require bitwise agreement before BF16 rounding."""

import torch

from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv, ordered_mv_tiled

torch.manual_seed(67)
for tokens, outputs, width, tile in [
    (4, 8, 3072, 4),
    (17, 9, 768, 2),
    (19, 7, 64, 4),
    (512, 8, 16, 8),
    (17, 9, 64, 16),
]:
    x = torch.randn(tokens, width).bfloat16()
    w = torch.randn(outputs, width).bfloat16()
    # Cancellation across lanes makes a changed reduction order observable.
    x[0, :8] = torch.tensor([2**24, 1, -(2**24), 1, 1, 1, 1, 1])
    w[0].fill_(1)
    args = (x.view(torch.uint16), w.view(torch.uint16))
    reference = torch.full((tokens, outputs), torch.nan)
    guard = torch.full((tokens + tile, outputs), torch.nan)
    blocks = (outputs + 7) // 8
    ordered_mv[(blocks, tokens)](*args, reference, outputs, width, **OPTS)
    grid = (blocks, (tokens + tile - 1) // tile)
    ordered_mv_tiled[grid](*args, guard, outputs, tokens, width, tile, **OPTS)
    assert reference.isfinite().all() and guard[tokens:].isnan().all()
    assert torch.equal(guard[:tokens].view(torch.int32), reference.view(torch.int32))
