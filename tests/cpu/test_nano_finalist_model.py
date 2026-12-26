"""CPU admission, screen pinning and finalist dispatch contracts without torch."""

from itertools import product
from pathlib import Path

import pytest

from vllm_cdna2.io import digest, sha
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano import kernel_search
from vllm_cdna2.models.mistral5_nano import run_finalist_model as runner

ALL_FLAGS = (
    fm.FLAG,
    "VLLM_CDNA2_NANO_4K",
    "VLLM_CDNA2_NANO_GRAPH_4K",
    "VLLM_CDNA2_NANO_PREFILL_4K",
    *fm.FUSION_FLAGS,
    *fm.LAYOUT_FLAGS,
    *fm.ARITHMETIC_FLAGS,
    *fm.EXPERIMENT_FLAGS,
    *fm.C4_FLAGS,
)


@pytest.fixture(autouse=True)
def clean_flags(monkeypatch):
    for name in ALL_FLAGS:
        monkeypatch.delenv(name, raising=False)


def admit(**patch):
    values = dict(
        candidate=True,
        draft=False,
        tp=1,
        spec=0,
        graph="0",
        prefill=False,
        tiles=(0, 0),
        single=None,
        tile=16,
        reuse=False,
        fusion=(False, False),
    )
    values.update(patch)
    return fm.select("c1", **values)


def test_off_default_and_c1_plan():
    assert fm.select("off", candidate=False, graph="1", fusion=(True, True)) is None
    plan = admit()
    assert plan == fm.Plan("c1", 1, fm.WIDE)
    assert plan.choice("gdp").options() == dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    assert plan.choice("score").options() == dict(num_warps=8, num_stages=1, enable_fp_fusion=False)
    assert plan.choice("mix").options() == dict(num_warps=4, num_stages=1, enable_fp_fusion=False)
    assert plan.choice("w1").tile == 32 and plan.choice("w1").waves == 2
    assert plan.choice("w2").tile == 8 and plan.choice("w2").waves == 2
    assert fm.expected_calls(plan) == {"gdp": 32, "score": 8, "mix": 8, "w1": 28, "w2": 28}


@pytest.mark.parametrize("name", ["c4", "c4-wide", "c4-narrow"])
def test_c4_plans_are_rejected_as_69_dependency(name):
    with pytest.raises(ValueError, match="#69"):
        fm.select(name, candidate=True, graph="0")


@pytest.mark.parametrize(
    "patch,message",
    [
        ({"candidate": False}, "ordered VLLM_CDNA2_NANO_4K=1"),
        ({"draft": True}, "target-only"),
        ({"tp": 2}, "TP1"),
        ({"spec": 1}, "speculation off"),
        ({"graph": "1"}, "GRAPH_4K=0"),
        ({"fusion": (True, False)}, "decode fusion"),
        ({"tiles": (8, 0)}, "row-major"),
        ({"single": (16, 16)}, "row-major"),
        ({"tile": 8}, "row-major"),
        ({"reuse": True}, "row-major"),
        ({"prefill": "yes"}, "boolean"),
    ],
)
def test_incompatible_runtime_arguments_fail_closed(patch, message):
    with pytest.raises(ValueError, match=message):
        admit(**patch)


def test_unknown_plan_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        fm.select("mystery", candidate=True, graph="0")


@pytest.mark.parametrize(
    "name,value",
    [
        ("VLLM_CDNA2_NANO_CONV_SILU", "1"),
        ("VLLM_CDNA2_NANO_GATED_RMS", "1"),
        ("VLLM_CDNA2_NANO_MXFP4_FP16", "1"),
        ("VLLM_CDNA2_NANO_MXFP4_INT8", "1"),
        ("VLLM_CDNA2_NANO_STACK_GDP", "1"),
        ("VLLM_CDNA2_NANO_FUSED_ROUTER", "1"),
        ("VLLM_CDNA2_NANO_FUSED_WRITER", "1"),
        ("VLLM_CDNA2_NANO_OVERLAP_EXPERTS", "1"),
        ("VLLM_CDNA2_NANO_MXFP4_STREAM", "1"),
        ("VLLM_CDNA2_NANO_C4", "1"),
        ("VLLM_CDNA2_NANO_C4_EAGER", "1"),
        ("VLLM_CDNA2_NANO_C4_GRAPH", "1"),
        ("VLLM_CDNA2_NANO_PETIT_W1", "8"),
        ("VLLM_CDNA2_NANO_PETIT_W2", "32"),
        ("VLLM_CDNA2_NANO_SINGLE", "16/16"),
        ("VLLM_CDNA2_NANO_EXPERT_TILE", "8"),
        ("VLLM_CDNA2_NANO_EXPERT_REUSE", "1"),
    ],
)
def test_environment_conflicts_fail_closed(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        admit()


@pytest.mark.parametrize("name", ALL_FLAGS[4:])
def test_invalid_flag_values_rejected(monkeypatch, name):
    monkeypatch.setenv(name, "yes")
    with pytest.raises(ValueError, match=name):
        admit()


def test_explicit_zero_flags_are_accepted(monkeypatch):
    for name in ALL_FLAGS[1:]:
        if name == "VLLM_CDNA2_NANO_SINGLE":
            continue
        if name in ("VLLM_CDNA2_NANO_EXPERT_TILE",):
            monkeypatch.setenv(name, "16")
        else:
            monkeypatch.setenv(name, "0")
    assert admit() == fm.Plan("c1", 1, fm.WIDE)


def screen_report():
    root = Path(runner.__file__).resolve().parents[2]
    sources = {source: sha(root / source) for source in runner.MODEL_SCREEN_SOURCES}
    plans = [fm.WIDE.split("/")]
    groups = [
        [choice.name for choice in kernel_search.GRID[key]] for key in ("gdp", "score", "mix", "w1", "w2")
    ]
    for plan in product(*groups):
        plan = list(plan)
        if plan not in plans:
            plans.append(plan)
            if len(plans) == 24:
                break
    entries = [dict(plan=plan, nominated_by="c1" if index < 12 else "c4") for index, plan in enumerate(plans)]
    return {
        "model": "mistral5_nano",
        "target": "gfx90a",
        "device_execution": False,
        "evidence": "compile_and_interpret",
        "widths": [512, 2048],
        "control": list(kernel_search.BASELINE),
        "parameters": {
            name: dict(op=choice.op, waves=choice.waves, tile=choice.tile)
            for name, choice in kernel_search.CHOICES.items()
        },
        "sources": sources,
        "rankings": {
            "c1": {"finalists": [dict(rank=i, **entry) for i, entry in enumerate(entries, 1)]},
            "c4": {"finalists": [dict(rank=i, **entry) for i, entry in enumerate(reversed(entries), 1)]},
        },
    }


def test_screen_pins_report_and_sources(monkeypatch):
    report = screen_report()
    monkeypatch.setattr(runner, "MODEL_SCREEN", digest(report))
    design = runner.model_schedule(report)
    assert fm.WIDE in design["plans"]
    assert runner.admission("c1", report) == fm.Plan("c1", 1, fm.WIDE)
    with pytest.raises(ValueError, match="#69"):
        runner.admission("c4-wide", report)
    changed = screen_report()
    changed["device_execution"] = True
    monkeypatch.setattr(runner, "MODEL_SCREEN", digest(changed))
    with pytest.raises(ValueError, match="verified offline"):
        runner.model_schedule(changed)
    changed = screen_report()
    key = next(iter(changed["sources"]))
    changed["sources"][key] = "0" * 64
    monkeypatch.setattr(runner, "MODEL_SCREEN", digest(changed))
    with pytest.raises(ValueError, match="Screened source changed"):
        runner.model_schedule(changed)
    changed = screen_report()
    changed["parameters"]["score-w8"]["waves"] = 1
    monkeypatch.setattr(runner, "MODEL_SCREEN", digest(changed))
    with pytest.raises(ValueError, match="Unscreened launch arguments"):
        runner.admission("c1", changed)


def fill(dispatch, *, nested=False, incomplete=False, capture=False):
    def body():
        if nested:
            return dispatch.forward(lambda: None)
        for op, count in fm.expected_calls(dispatch.plan).items():
            for _ in range(count - int(incomplete and op == "w2")):
                dispatch.note(op)
        return "result"

    return dispatch.forward(body, capture=capture)


def test_dispatch_exact_counts_and_failure_poisoning():
    plan = fm.Plan("c1", 1, fm.WIDE)
    dispatch = fm.Dispatch(plan)
    assert dispatch.receipt() == {
        "plan": "c1",
        "rows": 1,
        "key": fm.WIDE,
        "expected": fm.expected_calls(plan),
        "steps": 0,
        "calls": {name: 0 for name in fm.KERNELS},
        "active": False,
        "failed": False,
    }
    with pytest.raises(RuntimeError, match="outside"):
        dispatch.note("gdp")
    assert fill(dispatch) == "result"
    assert dispatch.steps == 1 and not dispatch.active and not dispatch.failed
    assert dispatch.calls == fm.expected_calls(plan)
    assert dispatch.receipt()["steps"] == 1

    with pytest.raises(ValueError, match="capture|graph"):
        fill(dispatch, capture=True)
    assert dispatch.steps == 1 and not dispatch.failed

    failed = fm.Dispatch(plan)
    with pytest.raises(ValueError, match="Nested"):
        fill(failed, nested=True)
    assert failed.failed and not failed.active and failed.steps == 0
    with pytest.raises(RuntimeError, match="failed, restart"):
        fill(failed)

    incomplete = fm.Dispatch(plan)
    with pytest.raises(ValueError, match="Incomplete"):
        fill(incomplete, incomplete=True)
    assert incomplete.failed and not incomplete.active and incomplete.steps == 0
    assert incomplete.receipt()["calls"] == {name: 0 for name in fm.KERNELS}

    unknown = fm.Dispatch(plan)

    def bad():
        unknown.note("gdp")
        unknown.note("mystery")

    with pytest.raises(ValueError, match="Unexpected"):
        unknown.forward(bad)
    assert unknown.failed and not unknown.active


def test_dispatch_run_falls_back_and_poisons(monkeypatch):
    plan = fm.Plan("c1", 1, fm.WIDE)
    dispatch = fm.Dispatch(plan)
    target, x = object(), object()
    monkeypatch.setattr(fm, "eligible", lambda *_: False)
    assert dispatch.run(target, x, lambda: "control") == "control"
    assert dispatch.receipt()["steps"] == 0
    monkeypatch.setattr(fm, "eligible", lambda *_: True)
    with pytest.raises(ValueError, match="Incomplete"):
        dispatch.run(target, x, lambda: "missing kernels")
    assert dispatch.failed
    with pytest.raises(RuntimeError, match="failed, restart"):
        dispatch.run(target, x, lambda: "control")


def test_only_c1_rows_are_representable():
    with pytest.raises(ValueError, match="C1"):
        fm.Dispatch(fm.Plan("c1", 4, fm.WIDE))
