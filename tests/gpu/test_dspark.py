"""MI210 only. Check device kernels before starting a real Mini engine."""

import pytest


def test_mi210_draft_registration(gfx90a):
    from vllm_cdna2 import plugin
    from vllm_cdna2.models.inkling2.backend.dspark import Inkling2DSparkModel
    from vllm_cdna2.models.inkling2_mini.dspark_config import MiniDSparkConfig

    _, devices = gfx90a
    (device,) = devices
    assert "MI210" in device["name"] and 63 << 30 <= device["bytes"] <= 65 << 30
    assert plugin.probe()["models"]["Inkling2DSparkModel"] == "vllm_cdna2.models.inkling2.backend.dspark"
    assert Inkling2DSparkModel.speculator_config_class is MiniDSparkConfig


def test_mini_draft_math(gfx90a):
    from vllm_cdna2.models.inkling2 import dspark_emulate as ref
    from vllm_cdna2.models.inkling2.backend.ops import dspark as ops

    torch, _ = gfx90a
    rng = torch.Generator().manual_seed(881)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    x, w = tensor(9, 4, 2304), tensor(2304)
    alpha = torch.tensor([0.125, 0.25, 0.5, 0.125], dtype=torch.bfloat16)
    actual = ops.mix_rmsnorm(x.cuda(), alpha.cuda(), w.cuda(), 1e-6)
    expected = ref.rms((x.float() * alpha[None, :, None]).sum(1), w, 1e-6)
    torch.testing.assert_close(actual.cpu(), expected, atol=0.002, rtol=0.01)
    qkv, qw, kw = tensor(8, 40 * 128), tensor(128), tensor(128)
    pos = torch.arange(1020, 1028)
    phase = torch.arange(1028)[:, None] * 1e6 ** (-torch.arange(64).float() / 64)
    table = torch.cat([phase.cos(), phase.sin()], -1)
    actual = qkv.cuda()
    ops.qk_norm_rope_(actual, pos.cuda(), qw.cuda(), kw.cuda(), table.cuda(), 24, 8, 1e-6)
    ref.qk(qkv, pos, qw, kw, table, 24, 8, 1e-6)
    torch.testing.assert_close(actual.cpu(), qkv, atol=0.002, rtol=0.01)
    raw, state = tensor(2, 768).float(), tensor(2, 256)
    for observed, wanted in zip(ops.markov_gate(raw.cuda(), state.cuda()), ref.gate(raw, state), strict=True):
        torch.testing.assert_close(observed.cpu(), wanted, atol=0, rtol=0)
    a, b = tensor(2, 201024), tensor(2, 201024)
    torch.testing.assert_close(
        ops.add_softcap(a.cuda(), b.cuda(), 30.0).cpu(), ref.cap(a, b, 30.0), atol=0.002, rtol=0.01
    )
    a = tensor(8, 18432)
    gate, up = a.float().chunk(2, -1)
    expected = (torch.nn.functional.silu(gate) * up).bfloat16()
    torch.testing.assert_close(ops.silu_and_mul(a.cuda()).cpu(), expected, atol=0.002, rtol=0.01)


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("splits", [1, 5])
@pytest.mark.parametrize("window", [0, 1032])
def test_paged_context_and_noncause_block(gfx90a, page, splits, window):
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash

    from vllm_cdna2.models.inkling2.backend.ops.attention import block_decode_attention

    torch, _ = gfx90a
    # Two disjoint requests. An old key should drop out only on local layers.
    # All queries must see the final value of their entire eight-token block.
    lengths = [1033, 9]
    pages = (lengths[0] + page - 1) // page
    cache = torch.zeros(2 * pages + 1, 8, page, 256, dtype=torch.bfloat16, device="cuda")
    k, v = cache.transpose(1, 2).split(128, -1)
    table = torch.arange(1, 2 * pages + 1, dtype=torch.int32, device="cuda").view(2, pages)
    slots = [page, page + 1024, page + 1032, -1, (pages + 1) * page, (pages + 1) * page + 8]
    value = torch.tensor([1024, 1024, 1024, 999, 9, 18], device="cuda", dtype=torch.bfloat16)
    value = value[:, None, None].expand(-1, 8, 128).contiguous()
    scale = torch.ones(1, device="cuda")
    triton_reshape_and_cache_flash(
        torch.zeros_like(value), value, k, v, torch.tensor(slots, device="cuda"), "bfloat16", scale, scale
    )
    assert not cache[0].count_nonzero().item()
    q = torch.zeros(16, 24, 128, dtype=torch.bfloat16, device="cuda")
    y = torch.empty(16, 3072, dtype=q.dtype, device="cuda")
    block_decode_attention(
        q,
        k,
        v,
        y,
        block_table=table,
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        cu_seqlens_q=torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda"),
        block=8,
        window=window,
        num_splits=splits,
    )
    for batch, expected in enumerate((2048 / 1032 if window else 3072 / 1033, 3)):
        rows = y[batch * 8 : (batch + 1) * 8]
        torch.testing.assert_close(rows, torch.full_like(rows, expected), rtol=0, atol=0)
