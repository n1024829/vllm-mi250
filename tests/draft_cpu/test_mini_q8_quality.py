"""Small CPU controls for the isolated Mini checkpoint comparison."""

from pathlib import Path

import pytest
import torch

from scripts import mini_q8_quality as study
from scripts.mini_q8_worker import replace, staged
from vllm_cdna2.io import read


@pytest.mark.parametrize(("past", "n"), [(68, 1), (128, 16)])
def test_rank_staging(past, n):
    def data(*shape):
        return torch.randn(*shape).bfloat16()

    q, gate, sinks = data(n, 24, 128), data(n, 3072), data(n, 24)
    bias = data(n + 128, 24, 1280)
    k, v = data(4, 8, 64, 256).transpose(1, 2).split(128, dim=-1)
    out = torch.empty_like(gate)
    meta = dict(
        cache_seqlens=torch.tensor([past + n]),
        num_actual_tokens=n,
        cu_seqlens_q=torch.tensor([0, n]),
        softmax_scale=128**-0.5,
        block_table=torch.tensor([[3, 1, 2]]),
    )
    seen = []

    def launch(x, keys, values, rel, g, s, dest, **kw):
        assert kw["q8"] and kw["num_splits"] == 52 and kw["max_query_len"] == len(x)
        assert x.stride() == (1536, 128, 1)
        assert keys.stride() == values.stride() == (32768, 256, 8192, 1)
        assert keys.data_ptr() + 256 == values.data_ptr()
        assert kw["block_table"].shape == (1, 128)
        end = kw["cache_seqlens"].item() - past
        a = slice(end - len(x), end)
        half = len(seen) // ((n + 7) // 8)
        seen.append((half, end))
        h = slice(half * 12, half * 12 + 12)
        assert torch.equal(x, q[a, h]) and torch.equal(s, sinks[a, h])
        assert torch.equal(rel, bias[a.start : end + 128, h])
        for live, rank in ((k, keys), (v, values)):
            expected = live[[3, 1, 2]].reshape(-1, 8, 128)[: past + end, half * 4 : half * 4 + 4]
            assert torch.equal(rank.reshape(-1, 4, 128)[: past + end], expected)
        dest.copy_(g)
        return "receipt"

    args = q, k, v, bias, gate, sinks, out, meta
    result, receipts = staged(*args, launch, str)
    assert torch.equal(result, gate)
    assert receipts == ["receipt"] * (2 * ((n + 7) // 8))
    with pytest.raises(ValueError, match="Missing Q8v"):
        staged(*args, lambda *a, **kw: None, str)
    meta["block_table"].zero_()
    with pytest.raises(ValueError, match="page map"):
        staged(*args, launch, str)


def test_exact_guard(tmp_path):
    original = torch.zeros(2, 2, dtype=torch.bfloat16)
    candidate = original.clone()
    path = tmp_path / "failure.json"
    replace(original, candidate, path)
    assert not path.exists()
    candidate[0, 1] = -0.0
    with pytest.raises(ValueError, match="differs"):
        replace(original, candidate, path)
    assert read(path)["first"] == [0, 1] and not original.signbit().any()
    candidate[0, 1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        replace(original, candidate, path)


def test_proof():
    visit = dict(n=16, seq=16, launches=4, binaries=["reader"], peak=1)
    scores = dict(rows=16, vocab=200058, sha256="digest")
    calls = [visit] * 8
    assert study.verify([*calls, scores], "q8", [(16, 16)], 16)["launches"] == 32
    for events in (
        calls,
        [*calls, scores, scores],
        [*calls[1:], scores],
        [*calls[1:], dict(visit, launches=0), scores],
    ):
        with pytest.raises(ValueError):
            study.verify(events, "q8", [(16, 16)], 16)
    with pytest.raises(ValueError):
        study.verify([*calls, scores], "restored", [(16, 16)], 16)


def test_disallow_checkout(tmp_path):
    (tmp_path / ".git").touch()
    with pytest.raises(ValueError, match="disposable"):
        study.stage(tmp_path, Path("unused"))
