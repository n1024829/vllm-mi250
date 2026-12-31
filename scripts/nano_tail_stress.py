"""Isolated #215 packed repair stress test. No checkpoint, no serving hooks."""

from scripts.nano_grouped_screen import check_tiles


def operands(k, n, *, split=False):
    """Cancellation around a BF16 midpoint using representable nonnegative inputs."""
    import torch

    # +1, then repeated half-ULP increments in lane zero, then -1.
    # A final pair lands on or near a rounding boundary. Include zero,
    # exact, below-half and above-half controls on distinct columns.
    x = torch.zeros(k, dtype=torch.bfloat16)
    x[0] = 1
    x[32 : k - 96 : 4] = 2.0**-24
    x[-96] = 1
    x[-64] = 2.0**-6
    x[-32] = 2.0**-14
    w = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
    s = torch.full((n, k // 32), 127, dtype=torch.uint8)
    w[:, -48] = 0x2A
    w[1::8, 16:-48] = 0
    w[2::8] = 0
    w[3::8, 16:-48] = 0x11
    w[4::8, 16:-48] = 0x33
    w[5::8, 16:-48] = 0xAA
    w[6::8, -16] = 0x21
    w[7::8, -16] = 0x23
    if split:
        # Keep small products in a separate ordered lane. Bias the
        # cancellation just below the midpoint by 128 half-ULPs.
        x[32:-96:4] = 0
        x[33:-128:4] = 2.0**-24
        x[-128] = 2.0**-17
        w[:, -64] = 0x2A
        w[2::8, -64] = 0
    return x, w, s


def screen(rows, k, n, repeat):
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from scripts.nano_grouped_repair import compact, estimate, repair_packed
    from vllm_cdna2.models.mistral5.mistral5_cpu import mx_input
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_stream

    ids = torch.arange(10, dtype=torch.int32, device="cuda").repeat(rows, 1)
    ids[-1, -1] = 10
    original = ids.clone()
    slots = ids.numel()
    routing = moe_align_block_size(ids, 32, 512, pad_sorted_ids=True)
    layout = check_tiles(ids, routing, 32)
    assert layout["padding"] > 0
    x, w, s = operands(k, n, split=True)
    torch.testing.assert_close(x, mx_input(x), rtol=0, atol=0)
    x = x.cuda().repeat(slots // repeat, 1)
    # Only eleven live banks are addressed. No random uninitialized experts.
    w = w.cuda().repeat(11, 1, 1)
    s = s.cuda().repeat(11, 1, 1)
    y = torch.full((slots + 1, n), float("nan"), dtype=x.dtype, device=x.device)
    mask = torch.full_like(y, 255, dtype=torch.uint8)
    opts = dict(num_stages=1, enable_fp_fusion=False)

    def ordered():
        ref = torch.empty_like(y[:-1])
        _expert_stream[(slots, n // 16)](x, w, s, ids, ref, k, n, repeat, 16, num_warps=1, **opts)
        return ref

    ref = ordered()
    assert torch.isfinite(ref).all() and (ref[:, ::8] == 2.0**-6 + 2.0**-13).all()
    kernel = estimate[(len(routing[1]), n // 32)](
        x, w, s, *routing, y, mask, slots, k, n, repeat, 32, num_warps=2, **opts
    )
    assert "v_mfma" in kernel.asm["amdgcn"]
    live = y[:-1]
    assert torch.isfinite(live).all() and mask[:-1].max() <= 1
    before = live.clone()
    flags = mask[:-1].bool()
    wrong = before.view(torch.int16) != ref.view(torch.int16)
    missed = wrong & ~flags
    compact[(slots, n // 128)](mask, n, num_warps=1, **opts)
    offsets = mask[:-1].view(-1, 128)
    expected = torch.where(flags.view(-1, 128), torch.arange(128, dtype=torch.uint8, device=x.device), 255)
    assert torch.equal(offsets, expected.sort(-1).values)
    repair_packed[(slots, n // 8)](x, w, s, ids, y, mask, k, n, repeat, num_warps=1, **opts)
    escaped = live.view(torch.int16) != ref.view(torch.int16)
    assert torch.equal(escaped, missed) and torch.equal(live[~flags], before[~flags])
    assert y[-1].isnan().all() and (mask[-1] == 255).all() and torch.equal(ids, original)
    assert torch.equal(ordered().view(torch.int16), ref.view(torch.int16))
    print(
        rows,
        k,
        layout,
        dict(
            words=ref.numel(),
            wrong=int(wrong.sum()),
            flags=int(flags.sum()),
            missed=int(missed.sum()),
            escaped=int(escaped.sum()),
            by_column=missed.view(-1, 8).sum(0).tolist(),
            control=ref[0, :8].tolist(),
            estimate=before[0, :8].tolist(),
            peak=torch.cuda.max_memory_allocated(),
        ),
        flush=True,
    )
    return int(escaped.sum())


if __name__ == "__main__":
    import torch

    if torch.cuda.device_count() != 1 or "MI210" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one MI210")
    for rows in (504, 384):
        torch.cuda.reset_peak_memory_stats()
        misses = screen(rows, 768, 4096, 10) + screen(rows, 4096, 768, 1)
        print(rows, "reject" if misses else "continue", misses, flush=True)
