import runpy
import sys

import numpy as np
import pytest

from scripts.mini_reader_build import check_codegen
from scripts.mini_reader_replay import CASES, differences, inputs, oracle, replay, run


def test_layout_is_exact_but_score_grouping_can_propagate():
    result = run()
    assert result["checked"] == 96
    assert result["grouping"]["score"] > 0
    assert result["grouping"]["merged"] > 0
    for experiment in result["isolated"].values():
        assert experiment["score"] == experiment["peak"] == 0
        assert experiment["partial"] > 0
    assert result["isolated"]["pv_width"]["mass"] == 0


def test_bad_second_page_is_detected_and_reversible():
    data = inputs(*CASES[-1])
    ref = replay(data, 0, 7)
    bad = replay(data, 0, 7, wrong_page=True)
    assert differences(ref, bad)["score"]["first"] == (0, 0, 32)
    with pytest.raises(AssertionError):
        oracle(data, 0, 7, bad)
    assert not differences(ref, replay(data, 0, 7, transposed=True))
    assert np.isneginf(ref["mass"][2, :9]).all()
    assert not ref["partial"][2, :9].any()
    assert replay(data, 3, 7) == {}


def test_replacement_is_private_and_old_state_cannot_pass():
    data = inputs(*CASES[2])
    other = replay(data, 1, 4)
    before = replay(data, 0, 4)
    table = data[5]
    table[0, 1] = len(data[4]) - 1
    after = replay(data, 0, 4, transposed=True)
    oracle(data, 0, 4, after)
    assert differences(before, after)["score"]["first"] == (0, 0, 32)
    assert not differences(other, replay(data, 1, 4))


@pytest.mark.parametrize("arm", ["control", "q8", "kq16", "kq32"])
def test_reject_codegen_drift(arm):
    shape = "16x16x16" if arm in ("kq16", "q8") else "32x32x8"
    row = dict(
        arm=arm,
        ops=[f"v_mfma_f32_{shape}bf16_1k"],
        mfma={"kq16": 32, "kq32": 24}.get(arm, 48),
        sgpr_spill_count=23 if arm == "control" else 0,
        vgpr_spill_count=0,
        private_segment_fixed_size=0,
        lds=16384,
        wavefront_size=64,
    )
    check_codegen(row)
    invalid = dict(
        ops=["v_mfma_f32_16x16x16f16"],
        mfma=row["mfma"] + 1,
        vgpr_spill_count=1,
        private_segment_fixed_size=4,
        lds=32768,
        wavefront_size=32,
    )
    if arm != "control":
        invalid["sgpr_spill_count"] = 1
    for field, value in invalid.items():
        with pytest.raises(ValueError):
            check_codegen({**row, field: value})


@pytest.mark.parametrize("probe", ["build", "replay", "interpret"])
def test_help_needs_no_compiler_or_archived_checkout(probe, monkeypatch, capsys):
    path = f"scripts/mini_reader_{probe}.py"
    monkeypatch.setattr(sys, "argv", [path, "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(path, run_name="__main__")
    assert result.value.code == 0
    assert "--help" in capsys.readouterr().out
