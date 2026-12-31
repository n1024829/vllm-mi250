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


def receipt(reverse=False, control="q16"):
    ref = {name: dict(output="bf16", binary="code") for name in rank.CASES}
    rows = [
        dict(kind="code", name="_reader_control", sha256=control),
        dict(kind="code", name="_reader_q8v", sha256="code"),
    ]
    for name in reversed(ref) if reverse else ref:
        for arm in rank.ARMS:
            rows.append(dict(kind="slice", case=name, arm=arm, code=control if arm == "control" else "code"))
            rows.append(dict(kind="replay", case=name, arm=arm, digest="bf16"))
    rows.append(dict(kind="complete", stage="layout", reverse=reverse, controls=ref))
    return rows


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_predecessor_requires_all_arms_and_correct_pass(tmp_path):
    path = tmp_path / "pass.jsonl"
    rows = receipt()
    assert rank.controls(write(path, rows), False)[0] == rows[-1]["controls"]
    with pytest.raises(ValueError):
        rank.controls(path, True)
    with pytest.raises(ValueError):
        rank.controls(write(path, rows[:2] + rows[3:]), False)
    for index, key, value in [
        (3, "digest", "stale"),
        (4, "code", "q16"),
        (5, "diff", {"count": 1}),
        (2, "code", "code"),
    ]:
        changed = rows.copy()
        changed[index] = {**rows[index], key: value}
        with pytest.raises(ValueError):
            rank.controls(write(path, changed), False)


@pytest.mark.parametrize("kind,field", [("slice", "code"), ("replay", "digest")])
@pytest.mark.parametrize("arm", rank.ARMS)
def test_duplicate_before_valid_record_is_rejected(tmp_path, kind, field, arm):
    rows = receipt(True)
    index = next(i for i, row in enumerate(rows) if row["kind"] == kind and row["arm"] == arm)
    rows.insert(index, {**rows[index], field: "other"})
    with pytest.raises(ValueError, match="Duplicate rank evidence"):
        rank.controls(write(tmp_path / "duplicate.jsonl", rows), True)


def test_same_outputs_with_different_q16_binary_do_not_unlock_integration(tmp_path):
    first = write(tmp_path / "forward.jsonl", receipt())
    second = write(tmp_path / "reverse.jsonl", receipt(True))
    assert rank.matched_controls(first, second) == receipt()[-1]["controls"]
    write(second, receipt(True, control="q16-changed"))
    with pytest.raises(ValueError, match="Layout pass changed"):
        rank.matched_controls(first, second)


def test_integrated_output_requires_identical_bits():
    ref = torch.zeros(1, dtype=torch.bfloat16)
    rank.exact("example", "control", ref, ref)
    with pytest.raises(ValueError, match="mismatch"):
        rank.exact("example", "changed", ref, -ref)
    with pytest.raises(ValueError, match="Nonfinite"):
        rank.exact("example", "poison", ref, ref * float("nan"))
