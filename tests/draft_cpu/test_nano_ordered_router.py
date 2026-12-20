"""Shape-independent device checks for router weighting."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def router(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import ordered_router

    return ordered_router


def test_bias_only_affects_ranking(router):
    scores = torch.linspace(-2, 2, 512)[None]
    bias = torch.zeros(512)
    bias[0] = 2.0
    gains, ids = router.ordered_route(scores, bias)
    assert ids[0].tolist() == [0] + list(range(511, 502, -1))
    expected = scores.sigmoid().gather(-1, ids.long())
    torch.testing.assert_close(gains, expected / expected.sum(-1, keepdim=True) * 3.16)


def test_equal_scores(router):
    gains, ids = router.ordered_route(torch.zeros(1, 512), torch.zeros(512))
    assert ids[0].tolist() == list(range(10))
    torch.testing.assert_close(gains, torch.full((1, 10), 0.316))
    old = router.model.routed
    with router.router("ordered"):
        assert router.model.routed is not old
    assert router.model.routed is old


def test_sum_tail_precedes_vector_lanes(router):
    x = torch.randn((128, 512), generator=torch.Generator().manual_seed(562))
    gains, ids = router.ordered_route(x, torch.zeros(512))
    scores = (1.0 + (-x.double()).exp().float()).double().reciprocal().float()
    selected = scores.gather(-1, ids.long())
    divisor = selected[:, 8] + selected[:, 9]
    for lane in range(8):
        divisor += selected[:, lane]
    expected = (selected.double() / divisor[:, None].double()).float() * 3.16
    assert torch.equal(gains, expected)


def test_vector_sigmoid_accuracy_and_guards(router):
    from vllm_cdna2.models.mistral5_nano import ordered_sigmoid

    x = torch.linspace(-110, 110, 65536)
    scores = ordered_sigmoid.sigmoid(x)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, x.sigmoid(), rtol=3e-7, atol=1e-37)
    with pytest.raises(ValueError):
        ordered_sigmoid.sigmoid(x.double())
    logits = torch.randn((128, 512), generator=torch.Generator().manual_seed(763))
    bias = torch.randn(512, generator=torch.Generator().manual_seed(887)) * 0.01
    gains, ids = router.ordered_route(logits, bias, vector_exp=True)
    scores = ordered_sigmoid.sigmoid(logits)
    expected = torch.argsort(scores + bias, descending=True, stable=True)[:, :10]
    assert torch.equal(ids.long(), expected)
    torch.testing.assert_close(gains.sum(-1), torch.full((len(logits),), 3.16))


def test_vector_convolution_and_masked_attention():
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_silu, vector_softmax

    gen = torch.Generator().manual_seed(310)
    x = torch.randn((64, 16896), generator=gen) * 3
    exact = torch.backends.cpu.get_cpu_capability() == "AVX2" and torch.__version__ == "2.13.0+rocm10.1.0"
    expected = torch.nn.functional.silu(x)
    if exact:
        assert torch.equal(vector_silu(x), expected)
    else:
        torch.testing.assert_close(vector_silu(x), expected, atol=1e-6, rtol=3e-7)
    for n in (16, 128, 2048):
        counts = (1, 3, 7, 8, 9, min(47, n), n - 1, n)
        score = torch.randn((len(counts), 16, n), generator=gen) * 2
        live = torch.arange(n)[None, :] < torch.tensor(counts)[:, None]
        score.masked_fill_(~live[:, None, :], torch.nan)
        result = vector_softmax(score, live)
        for i, count in enumerate(counts):
            ref = score[i, :, :count].contiguous().softmax(-1)
            actual = result[i, :, :count]
            if exact:
                assert torch.equal(actual, ref)
            else:
                torch.testing.assert_close(actual, ref, rtol=3e-6, atol=1e-7)
            assert not result[i, :, count:].any()


def test_ordered_target_rejects_unsupported_bank(router):
    from types import SimpleNamespace

    from vllm_cdna2.models.mistral5_nano.ordered_target import ordered_target

    for setting in (dict(tp=2), dict(draft=True), dict(serial_projections=False), dict(observer=object())):
        kwargs = dict(tp=1, draft=False, serial_projections=True, observer=None)
        kwargs.update(setting)
        with pytest.raises(ValueError, match="serial TP1"), ordered_target(SimpleNamespace(**kwargs)):
            pass
