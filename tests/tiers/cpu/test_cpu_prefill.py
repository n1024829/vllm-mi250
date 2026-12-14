"""Synthetic dispatch, scatter and weight-load checks for the paired Mini wheel."""

from collections import Counter

import pytest

from cdna2 import stage
from cdna2.io import read
from cdna2.models import ROOT
from scripts import cpu_prefill as cpu, prefill_stage


def test_chunk_boundaries_and_loop_visits():
    assert cpu.visit_counts() == {"nvfp4": 44, "mxfp8": 4}
    shapes = {
        255: ([255], 0), 256: ([256], 1), 511: ([511], 1), 512: ([512], 1),
        513: ([512, 1], 1), 1024: ([512, 512], 2), 3840: ([512] * 7 + [256], 8),
    }
    for n, (expected, eligible) in shapes.items():
        steps = list(cpu.chunks(n))
        assert [s["tokens"] for s in steps] == expected
        assert [s["offset"] for s in steps] == list(range(0, n, 512))
        assert sum(s["planner"] for s in steps) == eligible * 48
        assert sum(s["paired"] for s in steps) == eligible * 96
        assert sum(s["grouped"] for s in steps) == (len(steps) - eligible) * 96
        assert all(s["quantize"] == 96 for s in steps)
    for n, kind in ((0, "solo"), (4097, "solo"), (512, "other"), (True, "solo")):
        with pytest.raises(ValueError):
            list(cpu.chunks(n, kind))


def test_against_generated_forward(tmp_path, monkeypatch):
    # Reuse the existing launch spy on generated code, with no torch imports.
    from test_mini_prefill import dispatch

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    stage.assemble(tmp_path, 2, "lut-32x128+lut-32x64", read(ROOT / "scripts/mini-mi210-linear.json"), 3)
    stage.apply_mini_parity(tmp_path)
    code = prefill_stage.adapt(stage.check_tree(tmp_path, "mini-parity"))
    for nv in (False, True):
        for kind in ("solo", *cpu.FALLBACK):
            for n in (255, 256, 511, 512, 513, 1024, 3840) if kind == "solo" else (512,):
                for step in cpu.chunks(n, kind):
                    calls = Counter(dispatch(code, step["tokens"], nv, kind, 0))
                    for label, kernel in (("planner", "_pair_plan"), ("grouped", "_grouped_mm"),
                                          ("paired", "_paired_mm"), ("quantize", "_quantize_rows")):
                        assert step[label] == calls[kernel] * 48
                    if kind != "solo":
                        assert step["planner"] == step["paired"] == 0


def test_contradictory_metadata_must_fall_back():
    evidence = cpu.guard_witness()
    assert evidence["require_all"] is False
    assert evidence["disagreement"] == any(evidence["observed"])


@pytest.mark.parametrize("pattern", cpu.PATTERNS)
def test_gather_padding_and_load_counts(pattern):
    for n in (256, 511, 512):
        ids = cpu.routes(n, pattern)
        assert ids == cpu.routes(n, pattern) and ids != cpu.routes(n, pattern, 71)
        assert all(len(set(ids[i:i+8])) == 8 for i in range(0, len(ids), 8))
        layout = cpu.aligned(ids)
        slots, owners, live = layout
        assert len(owners) == {256: 248, 511: 375, 512: 376}[n]
        assert len(slots) == 16 * len(owners)
        widths = cpu.plan(owners, live)
        cpu.audit(ids, layout, widths)
        counts = Counter(ids)
        assert live == sum((v + 15) // 16 for v in counts.values())
        active = sum((v + 31) // 32 for v in counts.values())
        assert sum(widths) == live and widths.count(0) == len(widths) - active
        assert not any(widths[live:])
        costs = cpu.cost(layout, widths, True)
        assert costs["candidate_active"] == 72 * active
        assert costs["candidate_inactive"] == 72 * (len(widths) - active)
        assert costs["pairs"] + costs["singles"] == active
        for fmt, ratio in (("nvfp4", 9/16), ("mxfp8", 33/32)):
            saved = int((live - active) * 2304 * (2304 + 1152) * ratio)
            row = costs["formats"][fmt]
            assert row["saved_bytes"] == saved
            assert row["planner_limit_us_at_1TBps"] == saved / 1e6
        control = cpu.cost(layout, widths, False)
        assert control["candidate_active"] == control["control_active"]
        assert control["width_bytes"] == 0 and control["formats"]["nvfp4"]["saved_bytes"] == 0


def test_bad_leader_lost_tail_and_bad_gather():
    ids = cpu.routes(512, "odd")
    layout = cpu.aligned(ids)
    slots, owners, live = layout
    widths = cpu.plan(owners, live)
    assert widths.count(2) == 64 and widths.count(1) == 128
    assert owners[live] == owners[live - 1] and slots[live * 16] == 0
    for i, val, why in ((widths.index(1), 2, "cross-expert"), (live, 1, "stale"),
                        (live-1, 0, "lost"), (widths.index(2)+1, 1, "duplicate")):
        broken = widths.copy()
        broken[i] = val
        with pytest.raises(ValueError, match=why):
            cpu.audit(ids, layout, broken)
    for repeats in ((1, 1), (8, 8)):
        with pytest.raises(ValueError, match="projection source"):
            cpu.audit(ids, layout, widths, repeats)


def test_aggregate_counts_and_no_reuse_case():
    study = cpu.study()
    assert study["synthetic"] and not study["device_execution"] and study["budget"] == 512
    prompts = {p["tokens"]: p for p in study["prompts"]}
    for n in (255, 256):
        row = prompts[n]["estimated"]["dispersed"]
        assert row["saved_bytes"] == 0
    assert prompts[256]["chunks"][0]["planner"] == 48
    full = prompts[512]["estimated"]["dispersed"]
    assert full["control_fragments"] == full["candidate_fragments"] * 2
    mixed = prompts[513]["estimated"]["dispersed"]
    assert mixed["saved_bytes"] == full["saved_bytes"]
    assert mixed["candidate_fragments"] > full["candidate_fragments"]
    assert prompts[3840]["estimated"]["dispersed"]["saved_bytes"] == 7 * full["saved_bytes"]
