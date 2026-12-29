"""Stress the packed W2 midpoint with repeated FP32 half-ULP increments."""


def test_repeated_tie_and_nearby_control():
    import torch

    from scripts.nano_grouped_repair import compact, estimate, repair, repair_packed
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
    out[:, 0] = torch.nan
    compact[(t, 1)](flag, n, num_warps=1, **opts)
    assert (flag[:, 0] == 0).all() and (flag[:, 1:] == 255).all()
    repair_packed[(t, n // 8)](x, w, s, ids, out, flag, k, n, 1, num_warps=1, **opts)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_compact_slots_and_tails():
    import torch

    from scripts.nano_grouped_repair import compact

    for n in (32, 128, 160, 768, 4096):
        cols = torch.arange(n, device="cuda")
        flags = torch.stack(
            [
                cols < 0,
                cols >= 0,
                cols % 2 == 0,
                cols % 13 == 3,
                cols % 128 == 127,
                cols % 128 == 0,
            ]
        ).to(torch.uint8)
        width = (n + 127) // 128
        keys = torch.where(flags.bool(), (cols % 128).to(flags.dtype), 255)
        compact[(len(flags), width)](flags, n, num_warps=1, num_stages=1, enable_fp_fusion=False)
        for start in range(0, n, 128):
            expected = keys[:, start : start + 128].sort(dim=-1).values
            assert torch.equal(flags[:, start : start + 128], expected)


def test_scatter_repairs_only_selected_words():
    import torch

    from scripts.nano_grouped_repair import compact, repair_packed

    slots, n, k = 2, 160, 128
    x = torch.ones(slots, k, device="cuda", dtype=torch.bfloat16)
    x[1].fill_(2)
    ids = torch.tensor([1, 0], device=x.device, dtype=torch.int32)
    w = torch.zeros(2, n, k // 2, device=x.device, dtype=torch.uint8)
    w[0, :, 0] = 2
    w[1, :, 0] = 10
    s = torch.full((2, n, k // 32), 127, device=x.device, dtype=torch.uint8)
    cols = torch.arange(n, device=x.device)
    s[:, :, 0] += (cols % 8).to(s.dtype)
    flag = torch.stack([cols % 11 == 6, cols % 9 == 1]).to(torch.uint8)
    flag[0, [0, 127, 128, 159]] = 1
    value = torch.stack([-(2 ** (cols % 8)), 2 ** (1 + cols % 8)])
    expected = torch.where(flag.bool(), value, -336).to(x.dtype)
    out = torch.full_like(expected, -336)
    opts = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    compact[(slots, 2)](flag, n, **opts)
    repair_packed[(slots, n // 8)](x, w, s, ids, out, flag, k, n, 1, **opts)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
