"""Layout and receipt checks for the one-rank Mini reader probe."""

import json

import pytest
import torch

from scripts import mini_reader_rank as rank


@pytest.mark.parametrize("heads,width", [(12, 1), (12, 8), (24, 8)])
def test_projection_and_pages(monkeypatch, heads, width):
    # Exercise the actual fixture, substituting CPU storage for its CUDA allocations.
    def local(fn):
        def allocate(*args, **kw):
            return fn(*args, **dict(kw, device="cpu"))

        return allocate

    monkeypatch.setattr(torch.cuda, "manual_seed", lambda _: None)
    for attr in ("empty", "tensor", "full", "randperm"):
        monkeypatch.setattr(torch, attr, local(getattr(torch, attr)))
    data = rank.probe.fixture(((129, width), (128, 1)), False, heads=heads, pages_per_row=128, width=width)
    q, bias, gate, sinks, kv, table, cu, seq = data
    assert q.stride() == (heads * 128, 128, 1) and bias.stride() == (heads * 1280, 1280, 1)
    assert gate.stride() == sinks.stride() == (3280 if heads == 12 else 6552, 1)
    assert cu.tolist() == [0, width, width + 1] and seq.tolist() == [129 + width, 129]
    assert torch.isnan(q[width + 1 :]).all()
    assert torch.isnan(kv[table[1, 4], :, 1:]).all()
    assert (table[:, 5:] == -1).all()
    if heads == 12:
        run = rank.Rank({}, data, 26)
        assert run.k.stride() == run.v.stride() == (32768, 256, 8192, 1)
        assert run.v.storage_offset() - run.k.storage_offset() == 128
        assert run.parts.shape == (64, 2 * width, 12, 128)
        assert run.raw.stride(0) == 1536 and run.mass.stride(0) == 64 * 2 * width


def test_predecessor_requires_all_arms_and_correct_pass(tmp_path):
    ref = {name: dict(output="bf16", binary="code") for name in rank.CASES}
    rows = []
    for name in ref:
        for arm in rank.ARMS:
            rows.append(
                dict(kind="slice", case=name, arm=arm, code="control" if arm == "control" else "code")
            )
            rows.append(dict(kind="replay", case=name, arm=arm, digest="bf16"))
    rows.append(dict(kind="complete", stage="layout", reverse=False, controls=ref))
    path = tmp_path / "pass.jsonl"

    def read(items, reverse=False):
        path.write_text("".join(json.dumps(row) + "\n" for row in items))
        return rank.controls(path, reverse)

    assert read(rows) == ref
    with pytest.raises(ValueError):
        read(rows, True)
    with pytest.raises(ValueError):
        read(rows[1:])
    for index, key, value in [(1, "digest", "stale"), (2, "code", "control"), (3, "diff", {"count": 1})]:
        changed = rows.copy()
        changed[index] = {**rows[index], key: value}
        with pytest.raises(ValueError):
            read(changed)


def test_integrated_output_requires_identical_bits():
    ref = torch.zeros(1, dtype=torch.bfloat16)
    rank.exact("example", "control", ref, ref)
    with pytest.raises(ValueError, match="mismatch"):
        rank.exact("example", "changed", ref, -ref)
    with pytest.raises(ValueError, match="Nonfinite"):
        rank.exact("example", "poison", ref, ref * float("nan"))
