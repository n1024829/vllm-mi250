"""CPU checks for the shared ModelOpt adapter, including a complete tiny routed MLP."""
import pytest
import torch

from cdna2 import ml4_probe, modelopt, packed


def tensors(e=4, n=32, k=32):
    rng = torch.Generator().manual_seed(123+n)
    return [torch.randint(256, (e, n, k//2), dtype=torch.uint8, generator=rng),
            torch.randint(38, 90, (e, n, k//16), dtype=torch.uint8, generator=rng),
            torch.linspace(.0021, .0137, e), torch.full((e,), .002)]


def decode(bank):
    w = bank.weight
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
    values = torch.empty((*w.shape[:-1], w.shape[-1]*2))
    values[..., ::2] = lut[(w % 16).long()]
    values[..., 1::2] = lut[(w // 16).long()]
    s = bank.weight_scale.view(torch.float8_e4m3fn).float() * bank.weight_scale_2[:, None, None]
    return (values * s.repeat_interleave(16, -1)).bfloat16().float()


@pytest.mark.parametrize("top", [1, 2, 4])
def test_routed(top):
    gate = modelopt.Bank(*tensors(n=16))
    up = modelopt.Bank(gate.weight.flip(1), gate.weight_scale.flip(1), gate.weight_scale_2, gate.input_scale)
    first = modelopt.Bank.gate_up(gate, up)
    second = modelopt.Bank(*tensors(n=32, k=16))
    x = torch.linspace(-2., 2., 96).reshape(3, 32).bfloat16()
    ids = torch.tensor([[0, 1, 2, 3], [3, 0, 2, 1], [1, 3, 0, 2]])[:, :top]
    gains = torch.arange(1, top+1).float().softmax(0).repeat(3, 1)
    a = ml4_probe.activation_reference(x, .002).float()
    g, u, d = [decode(b) for b in (gate, up, second)]
    expected = []
    for i in range(3):
        slots = []
        for j, e in enumerate(ids[i]):
            gate_value = (g[e] @ a[i]).bfloat16().float()
            up_value = (u[e] @ a[i]).bfloat16().float()
            z = (torch.nn.functional.silu(gate_value) * up_value).bfloat16().view(1, -1)
            act = ml4_probe.activation_reference(z, .002)[0].float()
            slots.append(((d[e] @ act) * gains[i, j]).bfloat16())
        expected.append(torch.stack(slots).float().sum(0).bfloat16())
    route = ml4_probe.route(ids.flatten().tolist(), 4, "cpu")
    actual = modelopt.routed(x, first, second, route, gains)
    assert torch.equal(actual, torch.stack(expected)) and actual.any()


@pytest.mark.parametrize("scale", [1/512, .00022125244140625, .26953125, 1.])
def test_activation_rounding(scale):
    w, s, g, a = tensors(k=128)
    b = modelopt.Bank(w, s.view(torch.float8_e4m3fn), g, a.fill_(scale))
    x = (torch.randn(17, 128, generator=torch.Generator().manual_seed(42))*scale*1024).bfloat16()
    x[0].zero_()
    x[1, :16] = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.]*2) * scale
    x[1, 8:16].neg_()
    x[2, ::16] = torch.tensor([126, 168, 200, 272, 448, 500, 650, 700]) * (6*scale)
    actual = modelopt.prepare(x, b)
    expected = ml4_probe.activation_reference(x, scale)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_scale_order_gains_and_remote():
    b = modelopt.Bank(*tensors(n=45, k=80))
    x = torch.linspace(-1., 1., 320).view(4, 80).bfloat16()
    gains = torch.tensor([.113, .7, .48, .96])
    ids = [3, -1, 0, 1]
    route = ml4_probe.route(ids, 4, "cpu")
    act = modelopt.prepare(x, b)
    expected = torch.stack([(decode(b)[e] @ act[i].float()) * gains[i] if e >= 0 else torch.zeros(45)
                            for i, e in enumerate(ids)]).bfloat16()
    y = modelopt.project(x, b, route, gains=gains)
    assert torch.equal(y, expected)
    assert torch.equal(y, modelopt.project(act, b, route, gains=gains, prepared=True, variant="packed"))
    late = (modelopt.project(act, b, route, prepared=True).float()*gains[:, None]).bfloat16()
    assert (late != y).any()
    assert not modelopt.project(x, b, ml4_probe.route([-1]*4, 4, "cpu")).any()


@pytest.mark.parametrize("which,value", [(0, torch.zeros(1)), (1, torch.zeros(4, 32, 1)),
                                         (1, torch.full((4, 32, 2), 127, dtype=torch.uint8)),
                                         (1, torch.full((4, 32, 2), 200, dtype=torch.uint8)),
                                         (2, torch.tensor([0., 1., 1., 1.])), (2, torch.ones(4, 3)),
                                         (2, torch.tensor([[1., 2.]]*4)), (3, torch.tensor([1., 1., 1., 2.])),
                                         (3, torch.tensor([float("inf")])), (3, torch.tensor([1.e-44]))])
def test_bad_bank(which, value):
    args = tensors()
    args[which] = value
    with pytest.raises(ValueError):
        modelopt.Bank(*args)


def test_reject_mismatched_fusion():
    w, s, g, a = tensors()
    b = modelopt.Bank(w, s, torch.stack([g, g], 1), torch.stack([a, a], 1))
    assert b.weight_scale_2.shape == (4,)
    for other in (modelopt.Bank(w, s, 2*g, a), modelopt.Bank(w, s, g, 2*a)):
        with pytest.raises(ValueError, match="Gate/up"):
            modelopt.Bank.gate_up(b, other)


def test_reject_ambiguous_calls():
    b = modelopt.Bank(*tensors())
    x = torch.ones((1, 32), dtype=torch.bfloat16)
    r = ml4_probe.route([0, 1, 2, 3], 4, "cpu")
    with pytest.raises(ValueError, match="calibrated"):
        packed.project(b.projection(4), x, b.weight, b.weight_scale, r)
    with pytest.raises(ValueError):
        modelopt.project(x, b, r, 4, gains=torch.ones(4))
    with pytest.raises(ValueError):
        modelopt.project(x.half(), b, r, 4)
    with pytest.raises(ValueError):
        modelopt.project(x, b, r, 4, variant="unverified")
    with pytest.raises(ValueError):
        modelopt.prepare(x.fill_(float("nan")), b)


def test_one_hot_synthetic_sample():
    w, s, g, a = tensors(e=2, n=32, k=128)
    result = ml4_probe.sample_case(dict(projection=packed.Projection("modelopt_nvfp4", 2, 32, 128, 1),
                                       weight=w.numpy().tobytes(), scales=s.numpy().tobytes(), layer=1, name="w2",
                                       globals=g.tolist(), input_scale=a[0].item()), "cpu")
    assert result["words"] == 1024


def test_all_valid_byte_pairs():
    assert ml4_probe.byte_pairs("cpu", "nvfp4") == 2 * 256 * 127
