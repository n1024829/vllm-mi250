"""These synthetic CPU controls need no vLLM installation, target or draft checkpoint."""

from math import prod

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_cdna2.models.ergo import ergo_dspark_cpu as draft


def reduced():
    return dict(
        draft.LOCK["config"],
        hidden_size=16,
        head_dim=4,
        intermediate_size=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        markov_rank=4,
        vocab_size=32,
        draft_vocab_size=32,
        sliding_window=5,
    )


def test_real_geometry_and_no_standalone_target_head():
    shapes = draft.shapes(draft.LOCK["config"])
    assert len(shapes) == 62
    assert shapes["fc.weight"] == (8192, 40960)
    assert shapes["confidence_head.proj.weight"] == (1, 8448)
    assert shapes["markov_head.markov_w2.weight"] == (262144, 256)
    assert (
        2 * sum(prod(x) for x in shapes.values()) + 6672 == draft.LOCK["files"]["model.safetensors"]["size"]
    )
    assert not any("lm_head" in key or "embed_tokens" in key for key in shapes)


@pytest.mark.parametrize("change", ["transpose", "dtype", "missing", "extra", "none"])
def test_validate_checkpoint_layout(tmp_path, change):
    c = reduced()
    w = {k: torch.zeros(shape, dtype=draft.BF) for k, shape in draft.shapes(c).items()}
    key = "markov_head.markov_w2.weight"
    if change == "transpose":
        w[key] = w[key].T.contiguous()
    elif change == "dtype":
        w[key] = w[key].float()
    elif change == "missing":
        del w[key]
    elif change == "extra":
        w["unexpected"] = torch.ones(1)
    path = tmp_path / "draft.safetensors"
    save_file(w, path)
    with safe_open(str(path), framework="pt", device="cpu") as data:
        if change == "none":
            draft.validate_layout(data, c)
        else:
            with pytest.raises(ValueError):
                draft.validate_layout(data, c)


def test_sliding_causal_includes_self_and_excludes_future():
    # 32,768 rows including the current query. The second query loses row 0.
    q = torch.zeros(2, 2, 4)
    k = torch.zeros(32769, 1, 4)
    v = torch.zeros_like(k)
    v[0, 0, 0] = 32768
    v[-1, 0, 1] = 32768
    result, stats = draft.attention(q, k, v, 32768)
    assert result.tolist() == [[1, 0, 0, 0] * 2, [0, 1, 0, 0] * 2]
    assert not stats["fp32_outside_tolerance"] and stats["first_outside_head_query_channel"] is None


def test_reduced_five_layers_and_anchor_isolation():
    c = reduced()
    rng = torch.Generator().manual_seed(101)
    w = {
        k: (
            torch.ones(*size) if len(size) == 1 else torch.randn(*size, generator=rng) / size[1] ** 0.5
        ).bfloat16()
        for k, size in draft.shapes(c).items()
    }
    taps, ids, x, readout = draft.target_fixture(c, 17, 42, 5)
    assert ids == [17] + [4] * 7
    assert torch.equal(x[1:], x[1].expand(7, -1))
    hidden, checks = draft.backbone(c, w.__getitem__, taps, x)
    assert [m["layer"] for m in checks] == list(range(5))
    assert readout(hidden).shape == (8, 32)
    cropped, _ = draft.backbone(c, w.__getitem__, taps, x, use_cropped=True)
    assert torch.equal(hidden, cropped)
    x[-1].neg_()
    changed, _ = draft.backbone(c, w.__getitem__, taps, x)
    assert torch.equal(hidden[:-1], changed[:-1])
    assert not torch.equal(hidden[-1], changed[-1])
    with pytest.raises(ValueError, match="features"):
        draft.backbone(c, w.__getitem__, taps[:, :-1], x)


def test_vanilla_chain_and_confidence_use_previous_token():
    # Each token biases its successor by 1. Confidence varies with the previous ID.
    w1 = torch.eye(10, dtype=draft.BF)
    w2 = w1.roll(1, dims=0)
    x = torch.ones(2, 8, 1, dtype=draft.BF)
    base = torch.zeros(2, 8, 10, dtype=draft.BF)
    prev = torch.tensor([0, 8])
    weight = torch.tensor([[0.5, *range(10)]], dtype=draft.BF)
    bias = torch.tensor([-0.25], dtype=draft.BF)
    ids, probs = draft.sample(x, base, prev, w1, w2, weight, bias)
    assert ids.tolist() == [list(range(1, 9)), [9, 0, 1, 2, 3, 4, 5, 6]]
    torch.testing.assert_close(probs, ((ids - 1) % 10 + 0.25).sigmoid())
    for i in range(2):
        solo = draft.sample(x[i : i + 1], base[i : i + 1], prev[i : i + 1], w1, w2, weight, bias)
        assert torch.equal(solo[0][0], ids[i]) and torch.equal(solo[1][0], probs[i])
    # No bias and exact ties must pick the lowest ID.
    assert not draft.sample(x, base, prev, w1, w2 * 0, weight, bias)[0].any()
    with pytest.raises(ValueError):
        draft.sample(x, base, torch.tensor([-1, 3]), w1, w2, weight, bias)
    with pytest.raises(ValueError):
        draft.sample(x[:, 1:], base[:, 1:], prev, w1, w2, weight, bias)
    base[0, 0, 5] = torch.nan
    with pytest.raises(ValueError):
        draft.sample(x, base, prev, w1, w2, weight, bias)
