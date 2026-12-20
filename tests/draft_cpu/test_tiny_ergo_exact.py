"""Portable tests for the explicit orders without requiring a particular BLAS dispatch."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.ergo_order_probe import witnesses
from vllm_cdna2.models.ergo import tiny_ergo_exact as exact
from vllm_cdna2.models.ergo.tiny_ergo_reference import moe


def test_cancellation_vectors_distinguish_the_three_reduction_trees():
    x, y = witnesses()
    assert x.shape == y.shape == (16002, 128)
    # Fixed first term, two remaining positions chosen without replacement.
    v = x.float()
    shared = exact.shared_sum(v)
    routed = exact.routed_sum(v)
    rms = exact.rms_sum(v)
    assert (shared != routed).sum() == 4305
    assert (shared != rms).sum() == 51
    assert (routed != rms).sum() == 4290
    assert torch.equal((exact.rms_sum(y.float().square()) - 2**24) / 2, rms)


def test_eager_comparison_and_compact_export():
    n = torch.arange(128)
    x = torch.stack([n % 3 - 1, n % 2, n % 7 - 3]).bfloat16()
    w = {
        "gate_kernel": torch.zeros(128, 16, dtype=exact.BF),
        "router_bias": torch.arange(16).float(),
        "expert_output_norm.scale": (1 + torch.arange(16)[:, None] + n[None, :] % 7).float() / 16,
        "shared_expert_output_norm.scale": 1 + (n % 4).float() / 4,
    }
    for key in ("up", "down"):
        w[key + "_proj"] = torch.full((16, 128, 64), 0x32, dtype=torch.uint8)
        w[key + "_proj_scale"] = torch.full((16, 128, 4), 122, dtype=torch.uint8)
        w["shared_" + key + "_proj"] = torch.eye(128, dtype=exact.BF)
        w[key] = exact.unpack(w[key + "_proj"], w[key + "_proj_scale"])
    expected = moe(x, dict(w, up_proj=w["up"], down_proj=w["down"]))
    actual = exact.expert_forward(x, w)
    archive = {}
    result = exact.compare_case("example", "held_out", expected, actual, w, archive)
    assert len(result["corrected"]) == len(exact.KEYS) == 13
    assert result["exported_rows"] == [0]
    ids = archive["example.expert_ids"][archive["example.routes"]]
    assert ids.tolist() == expected["ids"][:1].gather(1, expected["reduction_order"][:1]).tolist()
    assert archive["example.cpu_norm"].dtype.name == "uint16"
    # A correct output cannot mask an intermediate error.
    corrupted = dict(actual, norm=actual["norm"] + 1)
    with pytest.raises(ValueError, match="example.norm"):
        exact.compare_case("example", "held_out", expected, corrupted, w, {})
    with pytest.raises(ValueError, match="BF16"):
        exact.expert_forward(x.float(), w)


def test_model_replacement_is_rolled_back_even_on_error():
    class Abort:
        def __init__(self):
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=object()) for _ in range(4)])

        def __call__(self, **kwargs):
            assert all(isinstance(layer.mlp, exact.ReplayMLP) for layer in self.model.layers[1:])
            raise RuntimeError("Synthetic test")

    model = Abort()
    originals = [layer.mlp for layer in model.model.layers]
    with pytest.raises(RuntimeError, match="Synthetic test"):
        exact.corrected_forward(model, {i: {} for i in (1, 2, 3)}, torch.tensor([1]), 1)
    assert [layer.mlp for layer in model.model.layers] == originals


def test_holdouts_are_reproducible_and_disjoint_from_original_token_ranges():
    refs = {"short.tokens": torch.tensor([2]), "window.tokens": torch.arange(2, 516)}
    initial = list(exact.sequences(refs))
    assert [len(tokens) for _, phase, tokens, _ in initial if phase == "held_out"] == [1, 17, 257, 513]
    for (name, phase, tokens, keep), other in zip(initial, exact.sequences(refs), strict=True):
        assert name == other[0] and keep == other[3] and torch.equal(tokens, other[2])
        if phase == "held_out":
            assert int(tokens.min()) >= 1024
