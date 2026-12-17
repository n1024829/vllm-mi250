"""Quark activation rounding, independent routed MLP and separation from Ergo."""
import pytest
import torch

from cdna2 import ml4_probe, packed, quark


def bank(e=4, n=32, k=64, seed=42):
    rng = torch.Generator().manual_seed(seed)
    w = torch.randint(256, (e, n, k//2), dtype=torch.uint8, generator=rng)
    s = torch.randint(119, 126, (e, n, k//32), dtype=torch.uint8, generator=rng)
    return quark.Bank(w, s)


def decode(b):
    grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    w = b.weight
    codes = torch.stack([w % 16, w // 16], dim=-1).flatten(-2).long()
    q = torch.cat([grid, -grid])[codes]
    return q * torch.exp2(b.weight_scale.float()-127).repeat_interleave(32, -1)


def test_half_even_and_scale_carry():
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    x[:, :9] = torch.tensor([-.0, -.25, .75, -1.25, 1.75, 2.5, -3.5, 5., 6.])
    x[:, 32:35] = torch.tensor([[6.96875, .5, 2.5], [7., .5, 2.5]])
    y = quark.prepare(x, bank())
    assert y[0, :9].tolist() == [0., 0., 1., -1., 2., 2., -4., 4., 6.]
    assert y[0, :2].signbit().all()
    assert y[:, 32:35].tolist() == [[6., .5, 2.], [8., 0., 2.]]
    ml4_probe.equal("scale carry", y, ml4_probe.activation_reference(x))


def test_dynamic_groups():
    # Exercise both sides of every scale transition, including subnormal groups.
    peak = torch.arange(0x7f60, dtype=torch.int16).view(torch.bfloat16).float()
    x = (peak[:, None] * torch.linspace(-1, 1, 32)).bfloat16()
    y = quark.prepare(x, bank(k=32))
    ml4_probe.equal("BF16 peaks", y, ml4_probe.activation_reference(x))


def test_top4_both_activations_and_gain_order():
    gate, up, down = bank(), bank(seed=43), bank(n=64, k=32, seed=44)
    first = quark.Bank.gate_up(gate, up)
    x = torch.linspace(-2., 2., 192).view(3, 64).bfloat16()
    ids = [[3, 0, 2, 1], [1, 3, 0, 2], [2, 1, 3, 0]]
    routing = ml4_probe.route(sum(ids, []), 4, "cpu")
    gains = torch.tensor([[.13, .19, .23, .45]]*3)
    g, u, d = map(decode, (gate, up, down))
    a = ml4_probe.activation_reference(x).float()
    expected = []
    for i in range(len(x)):
        slots = []
        for j, e in enumerate(ids[i]):
            left = (g[e] @ a[i]).bfloat16().float()
            right = (u[e] @ a[i]).bfloat16().float()
            z = (torch.nn.functional.silu(left)*right).bfloat16().view(1, -1)
            b = ml4_probe.activation_reference(z)[0].float()
            slots.append(((d[e] @ b) * gains[i, j]).bfloat16())
        expected.append(torch.stack(slots).float().sum(0).bfloat16())
    y = quark.routed(x, first, down, routing, gains)
    ml4_probe.equal("top four", y, torch.stack(expected))
    ml4_probe.equal("fused control", quark.routed(x, first, down, routing, gains, variant="packed", fuse=True), y)
    assert y.any()


def test_down_rounds_before_dynamic_scale():
    b = bank(k=128)
    pairs = torch.zeros((3, 256), dtype=torch.bfloat16)
    pairs[0, 0] = 1.
    pairs[0, 128] = 9.5625
    pairs[1, :128] = 16.
    pairs[1, 128::32] = torch.tensor([6.96875, 7., 7.03125, -7.]) / 16
    gate, up = pairs.float().chunk(2, -1)
    product = torch.nn.functional.silu(gate) * up
    assert product[0, 0] < 7 and product.bfloat16()[0, 0] == 7
    q = quark.prepare_down(pairs, b)
    ml4_probe.equal("round before QDQ", q, ml4_probe.activation_reference(product.bfloat16()))
    assert q[0, 0] == 8 and q[1, ::32].tolist() == [6., 8., 8., -8.]
    for invalid in (pairs[:, :128].contiguous(), pairs.float(), pairs[:0], pairs.t()):
        with pytest.raises(ValueError):
            quark.prepare_down(invalid, b)


def test_remote_and_prepared():
    b = bank(n=45, k=96)
    x = torch.linspace(-1., 1., 384).view(4, 96).bfloat16()
    gains = torch.tensor([.113, .7, .48, .96])
    ids = [3, -1, 0, 1]
    route = ml4_probe.route(ids, 4, "cpu")
    a = ml4_probe.activation_reference(x)
    w = decode(b)
    expected = torch.stack([(w[e] @ a[i].float()) * gains[i] if e >= 0 else torch.zeros(45)
                            for i, e in enumerate(ids)]).bfloat16()
    y = quark.project(x, b, route, gains=gains)
    ml4_probe.equal("down", y, expected)
    ml4_probe.equal("prepared", quark.project(a, b, route, gains=gains, prepared=True), y)
    late = (quark.project(a, b, route, prepared=True).float()*gains[:, None]).bfloat16()
    assert (late != y).any()
    ergo = packed.ergo_project(x, b.weight, b.weight_scale, route, 1)
    assert (ergo != quark.project(x, b, route)).any()
    assert not quark.project(x, b, ml4_probe.route([-1]*4, 4, "cpu")).any()


def test_compact_routes():
    w13, w2 = bank(n=256, k=128), bank(n=128, k=128, seed=45)
    gains = torch.tensor([[.1, .2, .3, .4]])
    x = torch.linspace(-1., 1., 128).view(1, -1).bfloat16()
    for ids in ([3, 0, 2, 1], [2, -1, 0, 2], [-1]*4):
        aligned = ml4_probe.route(ids, 4, "cpu")
        expected = quark.routed(x, w13, w2, aligned, gains)
        compact = torch.tensor(ids, dtype=torch.int32)
        actual = quark.routed(x, w13, w2, compact, gains, variant="packed", fuse=True)
        ml4_probe.equal("compact", actual, expected)
    for invalid in (compact.long(), compact[:3], compact.view(1, 4), compact.repeat(2)[::2]):
        with pytest.raises(ValueError):
            quark.routed(x, w13, w2, invalid, gains)
    with pytest.raises(ValueError, match="one token"):
        quark.routed(x.repeat(2, 1), w13, w2, compact, gains.repeat(2, 1))


def test_reject_wrong_format():
    b = bank()
    x = torch.zeros((1, 64), dtype=torch.bfloat16)
    route = ml4_probe.route([0], 4, "cpu")
    for scale in (b.weight_scale.float(), b.weight_scale.repeat(1, 1, 2),
                  b.weight_scale.clone().fill_(255)):
        with pytest.raises(ValueError):
            quark.Bank(b.weight, scale)
    with pytest.raises(ValueError):
        quark.Bank.gate_up(b, bank(k=32))
    with pytest.raises(ValueError):
        quark.Bank(b.weight[:, :, :24].contiguous(), b.weight_scale)
    with pytest.raises(ValueError):
        quark.project(x, b, route, 4, gains=torch.ones(4))
    with pytest.raises(ValueError):
        quark.project(x, b, route, variant="unknown")
    with pytest.raises(ValueError):
        packed.project(b.projection(1), x, b.weight, b.weight_scale, route)
    with pytest.raises(ValueError):
        quark.prepare(x.fill_(float("nan")), b)
    with pytest.raises(ValueError):
        quark.prepare(x.fill_(torch.finfo(x.dtype).max), b)


def test_byte_pairs():
    assert ml4_probe.byte_pairs("cpu") == 2*256*251
