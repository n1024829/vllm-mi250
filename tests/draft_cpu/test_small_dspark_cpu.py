"""Small-specific rank, recurrence and capture tests without downloads."""

from functools import partial

import pytest
import torch

from vllm_cdna2.models.inkling2 import dspark_cpu as reference
from vllm_cdna2.models.inkling2 import dspark_emulate
from vllm_cdna2.models.inkling2.dspark import SMALL, profile
from vllm_cdna2.models.inkling2_small import small_dspark_cpu as small
from vllm_cdna2.models.inkling2_small import small_dspark_numerics as numeric
from vllm_cdna2.models.inkling2_small.small_dspark_numerics import reduced


def test_global_first_winner():
    ids = torch.tensor([[30, 10, 20], [3, 5, 7]], dtype=torch.int32)
    scores = torch.tensor([[2.0, 2.0, 1.0], [-3.0, -4.0, -2.0]])
    assert small.first_winner(scores, ids).tolist() == [10, 7]
    assert small.first_winner(scores.flip(1), ids.flip(1)).tolist() == [10, 7]
    with pytest.raises(ValueError):
        small.first_winner(scores, ids.long())


def test_padding_softcap_and_nan():
    x = torch.zeros(4, 32, dtype=torch.bfloat16)
    x[:, 30:] = torch.inf
    x[0, 3:5] = 50
    x[1, 0] = torch.nan
    x[1, 29] = 1
    x[2, :] = torch.nan
    x[3, 27:29] = torch.tensor([120, 200], dtype=x.dtype)
    xs = x.chunk(8, 1)
    bias = torch.zeros_like(x).chunk(8, 1)
    expected = small.choose(xs, bias, 30, 30)
    assert expected.tolist() == [3, 29, 0, 27]
    result = dspark_emulate.dspark_argmax(x, torch.zeros_like(x), 30, 30)
    assert result.dtype == torch.int64 and torch.equal(result, expected)
    x[1, 12] = torch.inf
    scores, ids = small.local_pair(x, 10, 30)
    assert scores.dtype == torch.float32 and ids.dtype == torch.int32
    assert scores[2] == -torch.inf and ids[2] == 10 and scores[1] == torch.inf
    assert x[1, 0].isnan()
    with pytest.raises(ValueError):
        small.choose(xs, bias, 28, 30)
    with pytest.raises(ValueError):
        small.choose(xs[:7], bias, 30, 30)


def test_small_raw_capture_order(tmp_path):
    captures = profile(SMALL)["target_layer_ids"]
    assert small.capture_markers(tmp_path, captures) == [*captures[:-1], 777]
    with pytest.raises(ValueError):
        small.capture_markers(tmp_path, captures[1:])


@torch.inference_mode()
def test_five_layers_and_recurrence():
    args = reduced()
    c, w, embed, head, taps, _ = args
    result = small.tp_forward(*args)
    expected = reference.reference(*args)
    errors = small.compare(result, expected)
    # BF16 partials on eight ranks differ from a single final BF16 rounding.
    # At the fifth position the local case ties at 4.9375, so the lower ID wins.
    assert result[0] == [5, 5, 5, 10, 5, 5, 5]
    assert expected[0] == [5, 5, 5, 10, 10, 5, 5]
    assert errors["first_difference"] == 4
    assert errors["matching_positions"] == 6
    assert errors["max_abs"]["hidden"] < 0.03
    assert all(errors["max_abs"][f"layers.{i}.mix"] == 0 for i in range(5))
    with pytest.raises(ValueError):
        small.tp_forward(c, w, embed, head, taps[:, :-1], 19)

    # With only one contributing rank per output row the extra partial casts
    # must not perturb the recurrence. Rotate the owner through every rank.
    for name, matrix in w.items():
        if name.endswith(("o_proj.weight", "down_proj.weight")):
            for rank, part in enumerate(matrix.chunk(8, 1)):
                part[torch.arange(len(part)) % 8 != rank] = 0
    control = small.compare(small.tp_forward(*args), reference.reference(*args))
    assert control["matching_positions"] == 7
    assert control["max_abs"]["hidden"] == 0


@pytest.mark.parametrize("attention,mlp", [("bf16", "fp32"), ("fp32", "bf16"), ("fp32", "fp32")])
def test_defer_partial_rounding(attention, mlp):
    args = reduced()
    policy = partial(numeric.projection, attention=attention, mlp=mlp)
    trial = small.tp_forward(*args, projection=policy)
    result = numeric.compare(trial, reference.reference(*args))
    assert trial[0] == [5, 5, 5, 10, 10, 5, 5]
    assert result["exact"] == (attention == mlp == "fp32")


@pytest.mark.parametrize("seed,length", [(911, 7), (10, 1), (12, 4), (14, 5), (16, 6), (18, 17)])
def test_aligned_rank_traces(seed, length):
    args = reduced(seed, length)
    actual = small.tp_forward(*args, projection=numeric.projection, attend=numeric.masked, joint_rnn=True)
    assert numeric.compare(actual, reference.reference(*args))["exact"]


@pytest.mark.parametrize("k", [6144, 18432])
def test_carry_order(k):
    # A unit added before the large terms cancel disappears in FP32. Terms
    # in the next lane or a later rank survive that cancellation.
    data = torch.ones(8, k, dtype=small.BF)
    weight = torch.zeros(4, k, dtype=small.BF)
    weight[:, 0] = 2.0**30
    weight[:, k // 8] = -(2.0**30)
    weight[torch.arange(4), [64, 1, 32, k // 8 + 64]] = 1.0
    parts, matrices = data.chunk(8, 1), weight.chunk(8, 1)
    result = numeric.carried_dot(parts, matrices)
    assert result.tolist() == [[0.0, 1.0, 1.0, 1.0]] * 8
    with pytest.raises(ValueError):
        numeric.carried_dot(parts[:-1], matrices[:-1])
    with pytest.raises(ValueError):
        numeric.carried_dot(parts, weight.float().chunk(8, 1))


def test_masked_prefix_does_not_leak():
    x = torch.ones(2, 6, 4, dtype=small.BF)
    k = torch.ones(4, 1, 4, dtype=small.BF)
    v = k.clone()
    v[0] = 999
    assert torch.equal(numeric.masked(x, k, v, 1), x.float())
    assert (numeric.masked(x, k, v, 0) > 1).all()


def test_baseline_requires_the_recorded_disagreement():
    args = reduced()
    control = reference.reference(*args)
    tp = small.tp_forward(*args)
    old = dict(
        anchor=args[-1],
        context=len(args[-2]),
        independent=control[0],
        tp8_vs_independent=small.compare(tp, control),
        stock_cpu_vs_independent=small.compare(control, control),
    )
    paths = dict(tp8=numeric.compare(tp, control), stock=numeric.compare(control, control))
    numeric.check_baseline(old, paths, args[-1], control)
    del old["tp8_vs_independent"]["max_abs"]["hidden"]
    with pytest.raises(ValueError, match="tp8 baseline"):
        numeric.check_baseline(old, paths, args[-1], control)


@pytest.mark.parametrize("accepted", range(8))
def test_seven_proposals_and_bonus(accepted):
    # A verifier that emits a known sequence. A mismatch must discard the entire suffix.
    def target(prefix):
        return torch.tensor(prefix)[:, None], [i + 1 for i in prefix]

    def propose(taps, anchor):
        assert taps[:, 0].tolist() == list(range(anchor))
        return list(range(anchor + 1, anchor + 1 + accepted)) + [999] * (7 - accepted), {}

    replay = reference.decode(target, propose, [0], 3)
    assert replay["parity"] and replay["accepted"] == 3 * accepted
    assert all(s["bonus"] == (accepted == 7) for s in replay["steps"])
    assert replay["generated"] == list(range(1, 5 + 3 * accepted))
