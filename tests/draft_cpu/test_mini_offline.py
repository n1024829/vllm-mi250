"""Small CPU fixtures for the Mini trajectory, drift and calibration tools."""

from io import StringIO
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.helpers import mini_calibration as cal
from tests.helpers import mini_prefix_drift as drift
from tests.helpers import mini_width_replay as replay
from tests.helpers.mini_cpu_target import FrozenWeights
from vllm_cdna2 import oracle


def test_readonly_experts_keep_shape_dtype_and_bytes(tmp_path):
    path = tmp_path / "sample.safetensors"
    values = {
        "model.mlp.experts.weight": torch.arange(18, dtype=torch.uint8).view(3, 6),
        "model.mlp.experts.weight_scale": torch.tensor(1.25),
        "model.embed": torch.ones(3, dtype=torch.bfloat16),
    }
    save_file(values, path)
    original = path.read_bytes()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        mapped = FrozenWeights(path, f)
        result = {k: mapped.get_tensor(k) for k in mapped.keys()}
    del mapped
    for key, val in values.items():
        assert result[key].dtype == val.dtype and torch.equal(result[key], val)
    assert path.read_bytes() == original


@pytest.mark.parametrize("width", [4, 7])
def test_batched_recurrence(monkeypatch, width):
    class Model:
        config = SimpleNamespace(draft_block_size=width + 1, markov_rank=1)

        def compute_base_logits(self, hidden):
            return hidden.new_zeros(len(hidden), 9)

        def markov_step(self, state, prev, context):
            bias = state.new_zeros(len(prev), 9)
            return state + 1, bias.scatter_(1, ((prev + 1) % 9)[:, None], 5)

        def markov_logits(self, base, bias):
            return base + bias

    def backbone(engine, cache, taps, offsets, anchors):
        return torch.zeros(len(anchors) * width, 3), torch.zeros(width, len(anchors), 1)

    monkeypatch.setattr(replay, "backbone", backbone)
    chains, probs = replay.propose(SimpleNamespace(draft=Model()), None, None, None, torch.tensor([0, 7]))
    assert chains == [[(i + n) % 9 for n in range(1, width + 1)] for i in (0, 7)]
    assert all(len(v) == width and all(0.9 < p < 1 for p in v) for v in probs)


def test_drift_visits_and_rows_are_independent():
    left = {(0, "weights"): torch.zeros(6, 2), (1, "layer"): torch.zeros(6, 2, dtype=torch.bfloat16)}
    right = {k: v.clone() for k, v in left.items()}
    right[0, "weights"][4, 1] = 1e-7
    right[1, "layer"][2, 0] = 0.5
    diff = drift.compare(left, right, 5)
    assert diff["first_stage"]["row"] == 4 and diff["first_stage"]["visit"] == 0
    assert diff["earliest_row"] == diff["first_bf16"] and diff["earliest_row"]["row"] == 2
    assert drift.compare(left, right, 2)["changed_stages"] == 0


def test_independent_projection_outer_and_scale():
    # A packed 0x22 holds two units. E4M3 56 decodes to one.
    nv = dict(
        w=torch.full((1, 1, 8), 34),
        w_scale=torch.tensor([[[56]]]),
        w_amax=torch.tensor([3.0]),
        w_outer_scale_denominator=torch.tensor(2.0),
    )
    assert cal.scalar_projection(nv, "w", 0, 0, [1.0] * 16, 0.25, "nvfp4") == 6.0
    mx = dict(w=torch.full((1, 1, 32), 56), w_scale=torch.tensor([[[128]]]))
    assert cal.scalar_projection(mx, "w", 0, 0, [1.0] * 32, 1.0, "mxfp8") == 64.0


def test_down_projection_compares_the_correct_route_maximum(monkeypatch):
    audit = cal.Audit()
    audit.samples = [{}]
    audit.row = -2
    audit.activations = [[1.0] * 16, [7.0] * 16]
    audit.ids = [0, 1]
    monkeypatch.setattr(cal.CPUProjection, "__call__", lambda *args: torch.zeros(2, 4))
    monkeypatch.setattr(cal, "scalar_projection", lambda *args: 0.0)
    values = torch.tensor([cal.numerics.activation(x, "nvfp4")[0] for x in audit.activations])
    args = ({}, "w2_weight", torch.tensor([0, 1]), values)
    audit(*args, torch.tensor([[1.0], [7.0]]), 1)
    assert [s["activation_mismatches"] for s in audit.samples[0]["w2_weight"]] == [0, 0]
    with pytest.raises(ValueError, match="order"):
        audit({}, "w2_weight", torch.tensor([1, 0]), values, torch.tensor([[1.0], [7.0]]), 1)
    with pytest.raises(ValueError, match="activation maximum"):
        audit(*args, torch.tensor([[7.0], [1.0]]), 1)


def test_local_logits_are_marked_and_require_unpadded_vocabulary(monkeypatch):
    monkeypatch.setattr(oracle, "vocab_size", lambda: 3)
    f = StringIO()
    assert cal.append_row(f, "a", 1, [1], torch.tensor([1.0, 3.0, 2.0])) == 1
    assert '"diagnostic":true' in f.getvalue() and '"independent":false' in f.getvalue()
    for invalid in ([1.0, 2.0], [0.0, float("inf"), 3.0]):
        with pytest.raises(ValueError):
            cal.append_row(f, "a", 1, [1], torch.tensor(invalid))
