"""Exercise the actual recursive TP1 split without loading a checkpoint or GPU kernel."""

import sys
from types import SimpleNamespace as Box

import pytest
import torch

from scripts import nano_cold_route as trial
from vllm_cdna2.models.mistral5_nano import model, ordered_router
from vllm_cdna2.models.mistral5_nano.layout import layers


@pytest.fixture
def worker(monkeypatch):
    experiment = Box(router=True, active=False)

    class Bank:
        tp = 1
        serial_projections = True
        ordered = Box(experiments=experiment, rms=lambda x, w: x)

        def __getitem__(self, key):
            return key

        def linear(self, x, name):
            return x

        def partial(self, latent, ids, gains, prefix):
            assert ids.shape == (1, 10) and gains.shape == (1, 10)
            return latent

    bank = Bank()
    target = Box(
        model=bank, tp=1, context_limit=4096, prefill=True, decode_graph=Box(four=False, failed=False)
    )
    config = Box(
        num_speculative_tokens=0,
        cache_config=Box(enable_prefix_caching=False),
        scheduler_config=Box(max_num_seqs=2, max_num_batched_tokens=512),
    )
    engine = Box(vllm_config=config, has_unfinished_requests=lambda: False)
    calls = []

    def launch(score, bias):
        assert score.shape == (1, 512)
        calls.append((score, bias))
        return torch.ones(1, 10), torch.arange(10).view(1, 10)

    def fallback(score, bias, *, vector_exp):
        assert vector_exp
        return torch.ones(1, 10), torch.arange(10, 20).view(1, 10)

    panel = Box(router_logits=lambda x, w: x[:, :512].float())
    monkeypatch.setitem(sys.modules, model.__package__ + ".ordered_panel", panel)
    monkeypatch.setattr(ordered_router, "ordered_route", fallback)
    monkeypatch.setattr(trial, "_launch", launch)
    return target, engine, calls


@pytest.mark.parametrize("rows", [6, 7])
def test_order_and_restore(worker, rows):
    target, engine, calls = worker
    bank = target.model
    dispatch = bank.ordered.experiments
    before = model.routed, ordered_router.ordered_route
    x = torch.arange(rows, dtype=torch.bfloat16)[:, None].expand(rows, 3072)
    with trial.prompt(target, engine, rows):
        for i, _, moe in layers():
            if moe:
                prefix = f"layers.{i}."
                out, ids = model.routed(bank, prefix, x, lambda z: z)
                assert [p for _, p in calls[-rows:]] == [prefix + "router_biases"] * rows
                assert torch.equal(torch.cat([row for row, _ in calls[-rows:]]), x[:, :512].float())
                assert torch.equal(out, x) and torch.equal(ids, torch.arange(10).expand(rows, 10))
        for active in (False, True):
            dispatch.active = active
            _, ids = model.routed(bank, prefix, x[:1], lambda z: z)
            assert ids.tolist() == [list(range(10, 20))]
        dispatch.active = False
    assert len(calls) == 28 * rows
    assert (model.routed, ordered_router.ordered_route) == before


@pytest.mark.parametrize(
    "key", ["tp", "serial", "prefix", "mtp", "active", "four", "busy", "router", "width"]
)
def test_profile(worker, key):
    target, engine, _ = worker
    target.tp = 2 if key == "tp" else 1
    target.model.serial_projections = key != "serial"
    engine.vllm_config.cache_config.enable_prefix_caching = key == "prefix"
    engine.vllm_config.num_speculative_tokens = int(key == "mtp")
    target.model.ordered.experiments.active = key == "active"
    target.model.ordered.experiments.router = key != "router"
    target.decode_graph.four = key == "four"
    engine.has_unfinished_requests = lambda: key == "busy"
    with pytest.raises(ValueError, match="cleared"):
        with trial.prompt(target, engine, 8 if key == "width" else 6):
            pytest.fail("accepted unsupported worker")


@pytest.mark.parametrize(
    "field, value",
    [
        ("decode_graph", None),
        ("decode_graph.failed", True),
        ("model.tp", 2),
        ("model.batch_mtp_gdp", True),
        ("model.ordered.experiments", None),
        ("model.ordered.experiments", Box(router=True)),
        ("context_limit", 8192),
        ("prefill", False),
        ("max_num_seqs", 4),
        ("max_num_batched_tokens", 1024),
    ],
)
def test_invalid_configuration(worker, field, value):
    target, engine, calls = worker
    obj = engine.vllm_config.scheduler_config if field.startswith("max_") else target
    *path, key = field.split(".")
    for attr in path:
        obj = getattr(obj, attr)
    setattr(obj, key, value)
    with pytest.raises(ValueError, match="cleared"), trial.prompt(target, engine, 6):
        pytest.fail("accepted invalid configuration")
    assert not calls


def test_missing_ordered_and_non_integer_rows(worker, monkeypatch):
    target, engine, _ = worker
    with pytest.raises(ValueError, match="cleared"), trial.prompt(target, engine, 6.0):
        pytest.fail("accepted non-integer rows")
    monkeypatch.delattr(type(target.model), "ordered")
    with pytest.raises(ValueError, match="cleared"), trial.prompt(target, engine, 6):
        pytest.fail("accepted missing ordered dispatch")


def test_short_dispatch_restores_both_bindings(worker, monkeypatch):
    target, engine, calls = worker
    original = model.routed

    def skip_last(bank, prefix, x, reduce):
        return original(bank, prefix, x[:-1] if len(x) > 1 else x, reduce)

    monkeypatch.setattr(model, "routed", skip_last)
    before = model.routed, ordered_router.ordered_route
    i = next(i for i, _, moe in layers() if moe)
    with pytest.raises(RuntimeError, match="Incomplete cold Nano router dispatch"):
        with trial.prompt(target, engine, 6):
            model.routed(target.model, f"layers.{i}.", torch.zeros(6, 3072), lambda z: z)
    assert len(calls) == 5
    assert (model.routed, ordered_router.ordered_route) == before


@pytest.mark.parametrize("fault", ["shape", "layer", "missing", "launch"])
def test_failure_restores_both_bindings(worker, monkeypatch, fault):
    target, engine, _ = worker
    before = model.routed, ordered_router.ordered_route

    def fail(*args):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(trial, "_launch", fail)
    with pytest.raises((ValueError, RuntimeError), match="Unexpected cold|Incomplete Nano|launch failed"):
        with trial.prompt(target, engine, 6):
            if fault != "missing":
                i = next(i for i, _, moe in layers() if moe)
                x = torch.empty(7 if fault == "shape" else 6, 3072)
                model.routed(target.model, "wrong" if fault == "layer" else f"layers.{i}.", x, None)
    assert (model.routed, ordered_router.ordered_route) == before
