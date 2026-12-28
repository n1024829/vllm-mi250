"""Stress the packed W2 midpoint with repeated FP32 half-ULP increments."""


def test_repeated_tie_and_nearby_control():
    import torch

    from scripts.nano_grouped_repair import estimate, repair
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_stream

    # x=1 is exactly representable after MX preparation. Each group uses
    # its own E8M0 scale. Only the first nibble of each group is nonzero
    # in the first 96 columns. Subsequent increments share lane zero.
    t, n, k = 2, 32, 4096
    x = torch.ones(t, k, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(1, n, k // 2, device=x.device, dtype=torch.uint8)
    w[:, :, :32:16] = 2
    w[:, :, 32] = 10
    w[:, :, 48::2] = 2
    s = torch.full((1, n, k // 32), 127 - 24, device=x.device, dtype=torch.uint8)
    s[:, :, 0] = 127
    s[:, :, 1] = 127 - 9
    s[:, 0, 1] = 127 - 8
    s[:, :, 2] = 127 - 16
    ids = torch.zeros(t, dtype=torch.int32, device=x.device)
    order = torch.full((16,), t, dtype=ids.dtype, device=x.device)
    order[0], order[1] = 1, 0
    owners = torch.zeros_like(ids)
    end = torch.full_like(ids[:1], 16)
    out = torch.full_like(x[:, :n].contiguous(), torch.nan)
    ref = torch.empty_like(out)
    flag = torch.full((t, n), 255, dtype=torch.uint8, device=x.device)
    opts = dict(num_stages=1, enable_fp_fusion=False)
    _expert_stream[(t, n // 16)](x, w, s, ids, ref, k, n, 1, 16, num_warps=1, **opts)
    # After the first three groups the disputed dot is exactly 2^-16
    # below the BF16 midpoint. Every subsequent 2^-24 addition rounds
    # back to an even FP32 word. Exact summation would round upward.
    assert 1000 * 2**-24 > 2**-16
    assert (ref == 1).all()
    estimate[(1, 1)](x, w, s, order, owners, end, out, flag, t, k, n, 1, 16, num_warps=2, **opts)
    assert torch.isfinite(out).all() and (flag[:, 0] == 1).all() and (flag[:, 1:] == 0).all()
    assert torch.equal(out[:, 1:], ref[:, 1:])
    # Exercise the repair even if this compiler happened to match on the tie.
    out[:, 0] = torch.nan
    repair[(t, n // 8)](x, w, s, ids, out, flag, k, n, 1, num_warps=1, **opts)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
