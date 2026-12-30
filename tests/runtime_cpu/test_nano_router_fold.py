"""Offline compilation and ordered arithmetic checks for the one-row Nano router."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("aligned", [False, True])
def test_router_fold_isa(aligned):
    from scripts import nano_router_fold as fold
    from tests.runtime_cpu.test_nano_experiments import compile_kernel

    router = fold.router
    constants = dict(HIGH=router._HIGH, LOW=router._LOW, POLY=router._POLY)
    compile_kernel(fold._parts, dict(X="*bf16", W="*bf16", Parts="*fp32"), {}, fold.OPTIONS, aligned=aligned)
    signature = dict(Parts="*fp32", Bias="*fp32", Gains="*fp32", Ids="*i32")
    compile_kernel(fold._finish, dict(**signature, Audit="*fp32"), constants, fold.OPTIONS, aligned=aligned)
    compile_kernel(fold._finish, signature, dict(**constants, Audit=None), fold.OPTIONS, aligned=aligned)


def test_router_fold_interpreter():
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(root / "tests/helpers/nano_router_fold.py")],
        env={**os.environ, "PYTHONPATH": pythonpath, "TRITON_INTERPRET": "1"},
        timeout=120,
        check=True,
    )


def test_installed_route_bypasses_logits_only_in_combined_capture(monkeypatch):
    from types import SimpleNamespace as Box

    from vllm_cdna2.models.mistral5_nano import (
        model,
        ordered_panel,
        ordered_router_fold,
        ordered_router_fused,
    )
    from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph

    class Bank(dict):
        tp = 1

    short = ShortGraph(parallel=True, residual=True, stream=True, fold=True)
    bank = Bank()
    notes, calls = [], []
    exp = Box(active=True, router=True, note=notes.append)
    bank.ordered = Box(short_graph=short, experiments=exp)
    row = Box(shape=(1, 3072))
    logits = Box(is_cuda=True, shape=(1, 512))
    decision = (object(), object())
    for name in short.experts:
        bank[name + "gate.weight"] = object()
        bank[name + "router_biases"] = Box(shape=(512,))

    def project(x, weight):
        calls.append("project")
        return logits

    def select(score, bias):
        assert score is logits
        calls.append("select")
        return decision

    def fold(x, weight, bias):
        prefix = short.experts[short.expert_calls]
        assert weight is bank[prefix + "gate.weight"] and bias is bank[prefix + "router_biases"]
        calls.append("fold")
        return decision

    monkeypatch.setattr(ordered_panel, "router_logits", project)
    monkeypatch.setattr(ordered_router_fused, "launch", select)
    monkeypatch.setattr(ordered_router_fold, "launch", fold)

    def body():
        short.calls, short.softmax_calls, short.panel_calls = 32, 8, 80
        short.residual_counts = (72, 101, 72)
        for prefix in short.experts:
            assert model._ordered_route(bank, prefix, row) == decision
            short.expert_calls += 1
            short.stream_dispatch["stream"] += 2

    first = short.experts[0]
    assert model._ordered_route(bank, first, [0]) == decision
    for capture in (False, True):
        short.forward(body, capture=capture)
        assert short.router_calls == 28
    assert model._ordered_route(bank, first, [0]) == decision
    assert calls == ["project", "select"] + ["fold"] * 56 + ["project", "select"]
    assert notes == ["router"] * 58

    with pytest.raises(RuntimeError, match="router fold"):
        short.forward(lambda: model._ordered_route(bank, short.experts[1], row), capture=True)
    exp.active = False
    with pytest.raises(RuntimeError, match="router fold"):
        short.forward(lambda: model._ordered_route(bank, first, row), capture=True)
    assert not short.active and short.captures == 1
