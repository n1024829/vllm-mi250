"""Offline checks for the component comparison. GPU evidence is separate."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.mini_reader_lab import delta, load, reader, reader_layouts, rounding


def test_both_roundings():
    # Short products are exact in binary64 here. Only the intermediate FP32 product changes.
    dot = np.array([1.25, 2.75, -1.5, 0.125], dtype="f")
    bias = np.array([0.125, -0.25, 0.75, 0.25], dtype="f")
    x = dot.astype(float) * float(np.float32(128**-0.5 * math.log2(math.e)))
    y = bias.astype(float) * float(np.float32(math.log2(math.e)))
    a, b = rounding(dot, bias)
    np.testing.assert_array_equal(
        a, [np.float32(u + float(np.float32(v))) for u, v in zip(x, y, strict=True)]
    )
    np.testing.assert_array_equal(
        b, [np.float32(float(np.float32(u)) + v) for u, v in zip(x, y, strict=True)]
    )
    assert delta(a, b)["count"] > 0
    assert not delta(a, a.copy())


def test_delta_preserves_signed_zero_and_masks():
    a = np.array([0.0, -np.inf, 1], dtype="f")
    b = np.array([-0.0, -np.inf, 2], dtype="f")
    diff = delta(a, b)
    assert diff["first"] == [0] and diff["count"] == 2
    assert diff["abs_p50_p99_max"] == [0.5, 0.99, 1.0]
    for invalid in (np.nan, np.inf, 1.0):
        b[1] = invalid
        with pytest.raises(ValueError):
            delta(a, b)


def test_pinned_inputs(tmp_path):
    (tmp_path / "attention.py").write_text("unexpected")
    with pytest.raises(ValueError, match="Unverified"):
        load(tmp_path)


def test_rewrite_requires_unique_sites():
    source = "def _reader_kq16():\n    s = tl.trans(tl.dot(k, tl.trans(q))) * scale_log2\n    s = s + bias.to(tl.float32) * 1.4426950408889634"
    fake = SimpleNamespace(reconstruct=lambda text, arm, width: (text, {}))
    assert reader(fake, source, "kq16") == source
    forced = reader(fake, source, "kq16_fma")
    assert "tl.fma(s, scale_log2," in forced and "Trace" not in forced
    with pytest.raises(ValueError):
        reader(fake, source + source, "kq16_fma")


def test_replay_rejects_stale_and_leaked_results(monkeypatch):
    import torch

    from scripts import mini_reader_device as device

    def fake_capture(call):
        call()
        return SimpleNamespace(replay=call)

    monkeypatch.setattr(device, "capture", fake_capture)
    for mode in ("ok", "stale", "leak"):

        def invoke(arm):
            run.y.zero_()
            run.y[:8] = 1 if mode == "stale" else run.table[0, 1]
            run.y[8:16] = run.table[0, 1] if mode == "leak" else 3

        run = SimpleNamespace(
            table=torch.tensor([[2, 1], [4, 3]]),
            kv=range(6),
            y=torch.empty(16, dtype=torch.bfloat16),
            mass=torch.empty(1),
            parts=torch.empty(1),
            invoke=invoke,
        )
        if mode == "ok":
            _, y = device.graph_checks(run, "control", ((129, 8), (2017, 8)))
            assert torch.equal(run.y, y) and run.table[0, 1] == 1
        else:
            with pytest.raises(ValueError, match="Missed page change"):
                device.graph_checks(run, "control", ((129, 8), (2017, 8)))


def test_wrong_mfma_fails_before_reporting(monkeypatch, tmp_path):
    from scripts import mini_reader_device as device

    monkeypatch.setattr(
        device, "metadata", lambda obj: dict(name="_reader_control", ops={"v_mfma_f32_32x32x8bf16_1k": 48})
    )
    with pytest.raises(ValueError, match="Wrong dispatch"):
        device.record(tmp_path, None, "_reader_q8")
    monkeypatch.setattr(
        device, "metadata", lambda obj: dict(name="_reader_q8", ops={"v_mfma_f32_32x32x8bf16_1k": 48})
    )
    with pytest.raises(ValueError, match="Unexpected MFMA"):
        device.record(tmp_path, None, "_reader_q8")
    assert not list(tmp_path.iterdir())


def test_grid_and_splits_do_not_change_logical_ownership():
    import torch

    from scripts.mini_reader_device import Run

    class Launch:
        def __getitem__(self, grid):
            def owners(*args, **kwargs):
                n = args[10]
                adjacent = grid[0] == 4
                order = []
                for z in range(grid[2]):
                    for y in range(grid[1]):
                        for x in range(grid[0]):
                            request, first = (x, z) if adjacent else (z, x)
                            order.extend((request, y, i) for i in range(first, 4109, n))
                return order

            return owners

    ns = dict(_reader_q8=Launch(), _reader_q8_near=Launch())
    unused = torch.empty((1, 1, 1, 1))
    data = (unused, unused, unused, unused, unused, torch.empty(4, 6), unused, torch.empty(4))
    run = Run(ns, data, 12, 128)
    original = run.read("q8", 0)
    near = run.read("q8+near", 0)
    assert near != original
    assert len(set(near)) == 4 * 4 * 4109
    assert sorted(near) == sorted(original) == sorted(run.read("q8+split", 0))


def test_layouts_resolve_score_and_pv_independently():
    def ir(first, second, score, pv):
        return f"""#mma = #ttg.amd_mfma<{{warpsPerCTA = [{first}]}}>
#mma1 = #ttg.amd_mfma<{{warpsPerCTA = [{second}]}}>
  %s = tt.dot %q, %k, %zero : tensor<32x128xbf16> -> tensor<32x64xf32, {score}>
  %acc = tt.dot %p, %v, %zero : tensor<32x64xbf16> -> tensor<32x128xf32, {pv}>"""

    normal = ir("2, 2", "4, 1", "#mma1", "#mma")
    trace = ir("4, 1", "2, 2", "#mma", "#mma1")
    assert reader_layouts(normal) == reader_layouts(trace)
    # Comparing a sorted set of declarations would miss this actual change.
    assert reader_layouts(normal) != reader_layouts(ir("2, 2", "4, 1", "#mma", "#mma1"))
    for bad in ("", normal.replace("#mma1>", "#unknown>"), normal + "\n" + normal.splitlines()[0]):
        with pytest.raises(ValueError):
            reader_layouts(bad)


@pytest.mark.parametrize("study", ("schedule", "mfma"))
@pytest.mark.parametrize("readers", (1, 2, 4))
def test_matched_grids_and_codegen(study, readers):
    from scripts.mini_reader_device import dispatch, matched_arms, split_count

    four = readers == 4
    arms = matched_arms(study, four)
    assert arms[0] == "control" and len(set(arms)) == len(arms)
    assert len(arms) == (3 if study == "mfma" else 7 if four else 5)
    bases = ("q8", "kq16_fma") if study == "schedule" else ("kq16_fma", "kq32_fma")
    for left, right in zip(arms[1::2], arms[2::2], strict=True):
        assert left.split("+")[1:] == right.split("+")[1:]
        for arm, base in zip((left, right), bases, strict=True):
            assert dispatch(arm) == base + ("_near" if four else "")
            splits = split_count(arm, 128 if four else 26 // readers)
            assert splits * readers * (4 if four else 8) == (2048 if four and "+balanced" not in arm else 416)
            assert sorted(i for start in range(splits) for i in range(start, 4109, splits)) == list(
                range(4109)
            )
    with pytest.raises(ValueError, match="C4 grid"):
        split_count("q8+near+balanced+suffix", 13)
