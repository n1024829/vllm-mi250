"""Exercise fixed-input replay and dispatch checks with small CPU tensors."""

from types import SimpleNamespace

import pytest
import torch

from scripts import mi210_mini_diagnostic as diagnostic
from vllm_cdna2.io import save


def test_live_split_replay_compares_words_even_if_both_paths_miss_live():
    seen = []

    def call(q, key, value, bias, gate, sinks, result, **kw):
        assert torch.isnan(result).all() and kw["cache_seqlens"].item() == 133
        assert torch.count_nonzero(key.view(-1, 8, 128)[133:]) == 0
        result.copy_(gate)
        splits = kw.get("num_splits")
        if splits:
            seen.append(splits)
            if splits == 26:
                result[0, 1] += 1
        result[0, 0] += 1

    reader = SimpleNamespace(gated_rel_attention=call, rel_decode_attention=call)
    shapes = dict(
        q=3072,
        key=144 * 8 * 128,
        value=144 * 8 * 128,
        gate=3072,
        sinks=24,
        relative_bias=24 * 144,
        gated_output=3072,
    )
    tensors = {
        key: {"decode": torch.ones(1, n, dtype=torch.bfloat16).expand(15, -1)} for key, n in shapes.items()
    }
    out = diagnostic.fixed_input(reader, torch, tensors, 6, "decode", "cpu", 26)
    assert seen == [1, 26, 13, 17]
    assert out["against_live"].pop("decode_26") == 2
    assert set(out["against_live"].values()) == {1}
    assert out["against_teacher"] == {"1": 0, "13": 0, "17": 0, "26": 1, "teacher_1": 0, "teacher_144": 0}


def test_split_dispatch_proof(tmp_path, monkeypatch):
    history = dict(cache_misses={"decode": [0]}, positions={"6": {"replay_misses": [0, 0]}})
    monkeypatch.setattr(diagnostic.parity_check, "convolution_history", lambda torch, path: history)
    for name in ("split", "split5"):
        torch.save(
            dict(partial=torch.zeros(15, 1, 24, 128), log2_lse=torch.zeros(15, 1, 24)),
            tmp_path / f"{name}.pt",
        )
    diagnostic.verify_partials(tmp_path, "untuned", True)
    with pytest.raises(ValueError, match="stock reader"):
        diagnostic.verify_partials(tmp_path, "untuned", False)
    for name in ("split", "split5"):
        save(tmp_path / f"{name}-differences.json", dict(partial=[0] * 15, log2_lse=[0] * 15))
    diagnostic.verify_partials(tmp_path, "default", False)
    with pytest.raises(ValueError, match="stock reader"):
        diagnostic.verify_partials(tmp_path, "untuned", True)

    history["positions"]["6"]["replay_misses"][0] = 1
    with pytest.raises(ValueError, match="replay mismatch"):
        diagnostic.verify_partials(tmp_path, "default", False)


@pytest.mark.parametrize("corrupt", ["empty", "nan", "infinite", "output"])
def test_reject_invalid_live_rows(tmp_path, corrupt):
    masses = torch.zeros(15, 2, 24)
    values = torch.zeros(15, 2, 24, 128)
    masses[4, 0, 3] = -torch.inf
    if corrupt == "output":
        values[4, 1, 3, 1] = torch.nan
    else:
        masses[4, 1, 3] = {"empty": -torch.inf, "nan": torch.nan, "infinite": torch.inf}[corrupt]
    torch.save(dict(log2_lse=masses, partial=values), tmp_path / "split.pt")
    with pytest.raises(ValueError, match="Invalid live"):
        diagnostic.verify_partials(tmp_path, "untuned", False)
