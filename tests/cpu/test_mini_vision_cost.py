"""No torch or device access needed to exercise the stock measurement contract."""

from contextlib import ExitStack
from types import SimpleNamespace as NS

import pytest

from tests.helpers import mini_vision_cost as cost


class Event:
    def record(self):
        self.recorded = True

    def elapsed_time(self, other):
        assert self.recorded and other.recorded
        return 0.5


def dispatch():
    boundaries = NS(tolist=lambda: [0, 385])
    return dict(
        causal=False,
        softmax_scale=0.125,
        max_seqlen_q=385,
        max_seqlen_k=385,
        cu_seqlens_q=boundaries,
        cu_seqlens_k=boundaries,
    )


def tensor():
    return NS(shape=(385, 16, 64), dtype="torch.bfloat16")


def module():
    return NS(forward=lambda x: x)


def test_scopes_and_restores_every_component():
    vision = NS(flash_attn_varlen_func=lambda q, k, v, **kwargs: v)
    flash = vision.flash_attn_varlen_func
    layers = [NS(mlp=module(), self_attn=NS(qkv_proj=module(), out_proj=module())) for _ in range(23)]
    encoder = NS(
        backbone=NS(layers=layers, embeddings=NS(patch_embedding=module())),
        proj_in=module(),
        proj_out=module(),
    )
    first = layers[0].mlp.forward
    t = tensor()
    with ExitStack() as stack:
        spans, bounds = cost.instrument(stack, encoder, vision, 385, Event)
        assert encoder.backbone.embeddings.patch_embedding.forward(t) is t
        for layer in layers:
            assert layer.self_attn.qkv_proj.forward(t) is t
            assert vision.flash_attn_varlen_func(t, t, t, **dispatch()) is t
            assert layer.self_attn.out_proj.forward(t) is t
            assert layer.mlp.forward(t) is t
        assert encoder.proj_in.forward(t) is t and encoder.proj_out.forward(t) is t
    assert flash is vision.flash_attn_varlen_func and first is layers[0].mlp.forward
    assert cost.totals(spans, bounds, 385) == dict(
        attention=11.5, qkv=11.5, output=11.5, mlp=11.5, projector=1, patch=0.5
    )
    bounds[-1] = NS(tolist=lambda: [0, 96, 385])
    with pytest.raises(ValueError, match="boundary"):
        cost.totals(spans, bounds, 385)
    spans["mlp"].pop()
    with pytest.raises(ValueError, match="counts"):
        cost.totals(spans, bounds, 385)


@pytest.mark.parametrize(
    "changes",
    [
        dict(causal=True),
        dict(softmax_scale=1),
        dict(max_seqlen_q=256),
        dict(max_seqlen_k=386),
        dict(cu_seqlens_k=object()),
        dict(cu_seqlens_q=None, cu_seqlens_k=None),
    ],
)
def test_bad_attention(changes):
    t = tensor()
    with pytest.raises(ValueError, match="dispatch"):
        cost.validate_call(t, t, t, dispatch() | changes, 385)


@pytest.mark.parametrize(
    "bad", [NS(shape=(384, 16, 64), dtype="torch.bfloat16"), NS(shape=(385, 16, 64), dtype="torch.float32")]
)
def test_bad_kv(bad):
    with pytest.raises(ValueError, match="dispatch"):
        cost.validate_call(tensor(), tensor(), bad, dispatch(), 385)


def test_samples():
    samples = list(range(11))
    assert cost.distribution(samples) == dict(median=5, minimum=0, maximum=10, samples=samples)
    for invalid in [[], samples[:-1], samples + [2], [float("nan")] * 11, [-1] * 11]:
        with pytest.raises(ValueError):
            cost.distribution(invalid)
