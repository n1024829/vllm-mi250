"""Flag, guard, fallback and component checks for the retained Nano router experiment."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import candidate, model, ordered_fp32
from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch
from vllm_cdna2.models.mistral5_nano.nano_evidence import routes_digest
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

PACKAGE = "vllm_cdna2.models.mistral5_nano."


def test_experiment_flags_and_layout(monkeypatch):
    for name in (*candidate.EXPERIMENT_FLAGS, "VLLM_CDNA2_NANO_4K", "VLLM_CDNA2_NANO_GRAPH_4K"):
        monkeypatch.delenv(name, raising=False)
    assert candidate.EXPERIMENT_FLAGS == ("VLLM_CDNA2_NANO_FUSED_ROUTER",)
    assert candidate.experiment_options() == (False,)
    with pytest.raises(ValueError, match="Unknown"):
        candidate.experiment_enabled("VLLM_CDNA2_NANO_UNKNOWN")
    name = candidate.EXPERIMENT_FLAGS[0]
    for bad in ("", "yes", "true", " 1", "2"):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match="0 or 1"):
            candidate.experiment_enabled(name)
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="requires VLLM_CDNA2_NANO_4K=1"):
        candidate.experiment_enabled(name)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    with pytest.raises(ValueError, match="requires VLLM_CDNA2_NANO_GRAPH_4K=1"):
        candidate.experiment_enabled(name)
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    assert candidate.experiment_options() == (True,)
    candidate.experiment_layout((True,), (0, 0), None, 16, False, (False, False))
    with pytest.raises(ValueError, match="fusion disabled"):
        candidate.experiment_layout((True,), (0, 0), None, 16, False, (True, False))
    for args in [
        ((32, 32), None, 16, False),
        ((0, 0), (16, 16), 16, False),
        ((0, 0), None, 8, False),
        ((0, 0), None, 16, True),
    ]:
        tiles, single, tile, reuse = args
        with pytest.raises(ValueError, match="layout"):
            candidate.experiment_layout((True,), tiles, single, tile, reuse, (False, False))
    monkeypatch.setenv(name, "0")
    assert candidate.experiment_options() == (False,)


def test_stream_conflict_with_router_and_fusion_guard(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import candidate

    for name in (
        candidate.MXFP4_STREAM,
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        "VLLM_CDNA2_NANO_MXFP4_INT8",
        *candidate.EXPERIMENT_FLAGS,
        *candidate.FUSION_FLAGS,
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "1")
    assert candidate.experiment_options() == (True,)
    candidate.experiment_layout((True,), (0, 0), None, 16, False, (False, False))
    monkeypatch.setenv(candidate.MXFP4_STREAM, "1")
    assert candidate.mxfp4_options() is True
    with pytest.raises(ValueError, match="MXFP4 stream"):
        candidate.experiment_layout((True,), (0, 0), None, 16, False, (False, False))
    with pytest.raises(ValueError, match="MXFP4 stream"):
        candidate.mxfp4_layout((0, 0), None, 16, False, fusion=(False, False))
    monkeypatch.setenv(candidate.MXFP4_STREAM, "0")
    with pytest.raises(ValueError, match="fusion disabled"):
        candidate.experiment_layout((True,), (0, 0), None, 16, False, (True, False))


def test_experiment_dispatch_exact_counts_poison_and_lifecycle():
    with pytest.raises(ValueError, match="requires"):
        ExperimentDispatch()
    dispatch = ExperimentDispatch(router=True)

    def router_body():
        for _ in range(28):
            dispatch.note("router")

    dispatch.forward(router_body, capture=False)
    assert dispatch.receipt() == {
        "router": True,
        "expected": {"router": 28},
        "warmups": 1,
        "captures": 0,
        "replays": 0,
        "calls": {"router": 28},
        "active": False,
        "failed": False,
    }
    dispatch.forward(router_body, capture=True)
    dispatch.note_replays(4)
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 1, 4)
    with pytest.raises(ValueError, match="Invalid"):
        dispatch.note_replays(-1)
    with pytest.raises(RuntimeError, match="outside"):
        dispatch.note("router")
    unknown = ExperimentDispatch(router=True)
    with pytest.raises(ValueError, match="Unknown"):
        unknown.forward(lambda: unknown.note("unknown"), capture=False)
    assert unknown.failed

    failed = ExperimentDispatch(router=True)
    with pytest.raises(ValueError, match="Incomplete"):
        failed.forward(lambda: None, capture=True)
    assert failed.failed and not failed.active
    assert failed.warmups == failed.captures == failed.replays == 0
    with pytest.raises(RuntimeError, match="failed"):
        failed.forward(lambda: None, capture=False)
    nested = ExperimentDispatch(router=True)
    with pytest.raises(ValueError, match="Nested"):
        nested.forward(lambda: nested.forward(lambda: None, capture=False), capture=False)
    assert nested.failed and not nested.active


def test_experiment_dispatch_composes_with_fusion_dispatch():
    fusion = candidate.FusionDispatch(conv=True, rms=False)
    experiment = ExperimentDispatch(router=True)

    def body():
        for _ in range(32):
            fusion.note("conv")
        for _ in range(28):
            experiment.note("router")

    def combined(capture):
        return fusion.forward(
            lambda: experiment.forward(body, capture=capture),
            capture=capture,
        )

    combined(False)
    combined(True)
    assert fusion.receipt()["calls"] == {"conv": 32, "rms": 0}
    assert experiment.receipt()["calls"] == {"router": 28}
    assert fusion.receipt()["warmups"] == experiment.receipt()["warmups"] == 1
    assert fusion.receipt()["captures"] == experiment.receipt()["captures"] == 1

    bad_fusion = candidate.FusionDispatch(conv=True, rms=False)
    bad_experiment = ExperimentDispatch(router=True)
    with pytest.raises(ValueError, match="Incomplete"):
        bad_fusion.forward(
            lambda: bad_experiment.forward(lambda: None, capture=False),
            capture=False,
        )
    assert bad_fusion.failed and bad_experiment.failed


def test_dispatch_bind_uses_capture_state(monkeypatch):
    flags = {"capturing": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: flags["capturing"])
    dispatch = ExperimentDispatch(router=True)
    bound = dispatch.bind(lambda buf: [dispatch.note("router") for _ in range(28)] and buf)
    token = torch.zeros(1)
    assert bound(token) is token
    flags["capturing"] = True
    assert bound(token) is token
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 1, 0)


def test_default_writer_path_and_residual_evidence():
    write_logit = torch.tensor([-4.65625, -3.5, -2.25])
    retention_logit = torch.tensor([-5.3125, -4.0, -3.0])
    tables = Tables({"probe": write_logit}, convolution="vector")
    tables.writer["z"] = ordered_fp32.coefficients(write_logit, retention_logit)
    assert not hasattr(tables, "experiments")
    streams = torch.ones((1, 3, 3072), dtype=cpu.BF)
    update = torch.full((1, 3072), 0.5, dtype=cpu.BF)
    recorded = []
    tables.evidence = NS(record_residual=lambda key, result: recorded.append((key, result)))
    expected = ordered_fp32.write(streams, update, tables.writer["z"])
    result = tables.write(streams, update, None, "z", 0.1)
    assert torch.equal(result, expected)
    assert len(recorded) == 1 and recorded[0][0] == "z" and torch.equal(recorded[0][1], expected)
    # A router guard does not introduce a residual-writer dispatch path.
    tables.experiments = ExperimentDispatch(router=True)
    assert torch.equal(tables.write(streams, update, None, "z", 0.1), expected)
    off = Tables({"probe": write_logit}, convolution="vector")
    off.writer["z"] = ordered_fp32.coefficients(write_logit, retention_logit)
    assert not hasattr(off, "experiments")
    assert torch.equal(off.write(streams, update, None, "z", 0.1), expected)
    with pytest.raises(ValueError, match="retention"):
        off.write(streams, update, None, "z", 0.05)


def test_router_fused_dispatch_and_fallback(monkeypatch):
    counts = {"logits": 0, "fused": 0, "control": 0}

    def fake_logits(x, weight):
        counts["logits"] += 1
        return torch.zeros((1, 512), dtype=torch.float32)

    def fake_fused(score, bias):
        counts["fused"] += 1
        return torch.zeros((1, 10), dtype=torch.float32), torch.zeros((1, 10), dtype=torch.int32)

    def fake_control(score, bias, *, vector_exp=False):
        counts["control"] += 1
        return torch.zeros((1, 10), dtype=torch.float32), torch.zeros((1, 10), dtype=torch.int32)

    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_panel", NS(router_logits=fake_logits))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_router_fused", NS(launch=fake_fused))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_router", NS(ordered_route=fake_control))

    class Bank:
        serial_projections = True
        tp = 1

        def __init__(self, ordered):
            self.ordered = ordered

        def __getitem__(self, key):
            if key.endswith("gate.weight"):
                return torch.zeros((512, 3072), dtype=cpu.BF)
            if key.endswith("router_biases"):
                return torch.zeros(512, dtype=torch.float32)
            if key.endswith("routed_expert_norm.weight"):
                return torch.ones(768, dtype=cpu.BF)
            return torch.ones(768, dtype=cpu.BF)

        def linear(self, x, name, activate=False):
            if name.endswith("routed_expert_down_proj"):
                return torch.zeros((len(x), 768), dtype=cpu.BF)
            if name.endswith("routed_expert_up_proj"):
                return torch.zeros((len(x), 3072), dtype=cpu.BF)
            return torch.zeros((len(x), 3072), dtype=cpu.BF)

        def partial(self, x, ids, gains, prefix):
            return x.float()

    dispatch = ExperimentDispatch(router=True)
    recorded_routes = []
    ordered = NS(
        experiments=dispatch,
        rms=ordered_fp32.rms,
        evidence=NS(record_route=lambda prefix, ids: recorded_routes.append((prefix, ids.clone()))),
    )
    bank = Bank(ordered)
    shortcut = torch.zeros((1, 3072), dtype=cpu.BF)

    def body():
        result = None
        for _ in range(28):
            result = model.routed(bank, "layers.0.", shortcut, lambda x: x)
        return result

    with patch.object(torch.Tensor, "is_cuda", True):
        result = dispatch.forward(body, capture=False)
        assert result[0].shape == (1, 3072) and result[1].shape == (1, 10)
        assert counts == {"logits": 28, "fused": 28, "control": 0}
        assert dispatch.calls["router"] == 28
        assert len(recorded_routes) == 28
        assert all(
            prefix == "layers.0." and ids.shape == (1, 10) and ids.dtype == torch.int32
            for prefix, ids in recorded_routes
        )
        # Outside active graph bodies the original ordered_route is used.
        model.routed(bank, "layers.0.", shortcut, lambda x: x)
        assert counts == {"logits": 29, "fused": 28, "control": 1}
        assert len(recorded_routes) == 29
        # Off path has no experiment object and never calls the fused kernel.
        off_bank = Bank(NS(rms=ordered_fp32.rms))
        model.routed(off_bank, "layers.0.", shortcut, lambda x: x)
        assert counts == {"logits": 30, "fused": 28, "control": 2}


def test_routes_digest_detects_mismatch_and_shape_errors():
    routes = [[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] for _ in range(28)]]
    original = routes_digest(routes)
    routes[0][5][3] = 511
    assert routes_digest(routes) != original
    with pytest.raises(ValueError, match="row"):
        routes[0][0] = [0]
        routes_digest(routes)
    with pytest.raises(ValueError, match="route id"):
        routes_digest([[[-1] + [0] * 9 for _ in range(28)]])
    with pytest.raises(ValueError, match="route step"):
        routes_digest([[[0] * 10 for _ in range(27)]])


def test_ordered_off_and_enabled_experiment_objects(monkeypatch):
    keys = (
        *candidate.EXPERIMENT_FLAGS,
        *candidate.FUSION_FLAGS,
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_PREFILL_4K",
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")

    def fake_tables(instance, values, *, convolution="native", reference_tail=False):
        instance.convolution = convolution
        instance.divide_readout = False
        instance.writer = {f"k{index}": object() for index in range(72)}
        instance.decay = {f"d{index}": object() for index in range(32)}

    monkeypatch.setattr(candidate.Tables, "__init__", fake_tables)
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_mx", NS(projector=lambda **kwargs: object()))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_device", NS(rms=ordered_fp32.rms))
    bank = NS(draft=False, tp=1, tiles=(0, 0), values={}, device="cpu")
    off = candidate.Ordered(bank, prefill=False)
    assert not hasattr(off, "experiments")
    assert not hasattr(off, "fusion")
    assert not hasattr(off, "evidence")

    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "1")
    enabled = candidate.Ordered(bank, prefill=False)
    assert isinstance(enabled.experiments, ExperimentDispatch)
    assert enabled.experiments.router
    assert enabled.experiments.receipt() == {
        "router": True,
        "expected": {"router": 28},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"router": 0},
        "active": False,
        "failed": False,
    }
    assert not hasattr(enabled, "fusion") and not hasattr(enabled, "evidence")
    monkeypatch.setenv("VLLM_CDNA2_NANO_FUSED_ROUTER", "0")
    rolled_back = candidate.Ordered(bank, prefill=False)
    assert not hasattr(rolled_back, "experiments")
    assert not hasattr(rolled_back, "fusion")
    assert not hasattr(rolled_back, "evidence")


def test_decode_graph_binds_fusion_and_experiment_dispatch(monkeypatch):
    from tests.draft_cpu import test_nano_decode_graph as legacy

    target = legacy.engine.__wrapped__(monkeypatch)
    flags = {"capturing": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: flags["capturing"])
    monkeypatch.setattr(
        legacy.dg, "Replay", lambda *, warmup: legacy.CaptureReplay(warmup=warmup, flags=flags)
    )
    fusion = candidate.FusionDispatch(conv=True, rms=False)
    experiment = ExperimentDispatch(router=True)
    target.model.ordered = NS(fusion=fusion, experiments=experiment, prefill=False, prefill_count=0)
    calls = {"body": 0, "active": []}

    def forward(bank, x, lookup, reduce):
        calls["body"] += 1
        calls["active"].append((bank.ordered.fusion.active, bank.ordered.experiments.active))
        if bank.ordered.fusion.active:
            for _ in range(32):
                fusion.note("conv")
        if bank.ordered.experiments.active:
            for _ in range(28):
                experiment.note("router")
        return x

    monkeypatch.setattr(legacy.model, "target", forward)
    graph = target.decode_graph
    x = torch.ones((1, 1))
    assert torch.equal(graph(target, x), x)
    assert calls["active"] == [(True, True)]
    assert fusion.receipt()["warmups"] == experiment.receipt()["warmups"] == 1
    assert fusion.receipt()["captures"] == experiment.receipt()["captures"] == 0
    assert torch.equal(graph(target, x), x)
    assert calls["active"] == [(True, True), (True, True)]
    assert fusion.receipt()["captures"] == experiment.receipt()["captures"] == 1
    assert fusion.receipt()["replays"] == experiment.receipt()["replays"] == 1
    assert torch.equal(graph(target, x), x)
    assert len(calls["active"]) == 2 and graph.replay_count == 2
    assert fusion.receipt()["replays"] == experiment.receipt()["replays"] == 2
    assert fusion.receipt()["calls"] == {"conv": 32, "rms": 0}
    assert experiment.receipt()["calls"] == {"router": 28}


def test_evidence_recorder_first_final_and_reused_slots():
    from vllm_cdna2.models.mistral5_nano.nano_evidence import EvidenceRecorder

    residual = [f"r{index}" for index in range(72)]
    route = [f"layers.{index}." for index in range(28)]
    recurrent = [f"layers.{index}." for index in range(32)]
    recorder = EvidenceRecorder(
        "cpu", residual_keys=residual, route_prefixes=route, recurrent_prefixes=recurrent
    )

    def step(value, slot):
        for key in residual:
            recorder.record_residual(key, torch.full((1, 3, 3072), value, dtype=cpu.BF))
        for prefix in route:
            recorder.record_route(prefix, torch.arange(10, dtype=torch.int32).reshape(1, 10))
        for prefix in recurrent:
            recorder.record_recurrent(
                prefix,
                torch.full((3, 16896), value, dtype=cpu.BF),
                torch.full((24, 64, 128), value, dtype=torch.float32),
                torch.tensor([slot], dtype=torch.int64),
            )

    recorder.begin_request()
    step(1.0, 1)
    recorder.after_step()
    step(2.0, 1)
    recorder.after_step()
    first = recorder.finish_request()
    assert first["steps"] == 2 and first["used_slots"] == [1] and first["reused_slots"] == []
    assert first["first"]["residual"] != first["final"]["residual"]
    assert first["route_digest"] == routes_digest(first["routes"])
    assert torch.equal(recorder.residuals, torch.full_like(recorder.residuals, 2.0))
    assert torch.equal(recorder.route_rows, torch.arange(10, dtype=torch.int32).expand(28, 10))
    assert torch.equal(recorder.conv, torch.full_like(recorder.conv, 2.0))
    assert torch.equal(recorder.memory, torch.full_like(recorder.memory, 2.0))
    assert recorder.slots.tolist() == [1] * 32

    recorder.begin_request()
    step(2.0, 1)
    recorder.after_step()
    second = recorder.finish_request()
    assert second["reused_slots"] == [1]
    assert second["first"]["residual"] == first["final"]["residual"]
    assert second["first"]["recurrent"] == first["final"]["recurrent"]
    with pytest.raises(ValueError, match="active"):
        recorder.after_step()
    with pytest.raises(ValueError, match="Unknown route"):
        recorder.begin_request()
        recorder.record_route("layers.999.", torch.zeros((1, 10), dtype=torch.int32))


def test_experiment_capture_failure_poisons_graph_without_eager_retry(monkeypatch):
    from tests.draft_cpu import test_nano_decode_graph as legacy

    target = legacy.engine.__wrapped__(monkeypatch)
    flags = {"capturing": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: flags["capturing"])
    monkeypatch.setattr(
        legacy.dg, "Replay", lambda *, warmup: legacy.CaptureReplay(warmup=warmup, flags=flags)
    )
    dispatch = ExperimentDispatch(router=True)
    target.model.ordered = NS(experiments=dispatch, prefill=False, prefill_count=0)
    calls = {"body": 0}

    def forward(bank, x, lookup, reduce):
        calls["body"] += 1
        if bank.ordered.experiments.active:
            count = 28 if calls["body"] == 1 else 27
            for _ in range(count):
                dispatch.note("router")
        return x

    monkeypatch.setattr(legacy.model, "target", forward)
    graph = target.decode_graph
    x = torch.ones((1, 1))
    assert torch.equal(graph(target, x), x)
    assert calls["body"] == 1 and dispatch.calls["router"] == 28
    with pytest.raises(ValueError, match="Incomplete"):
        graph(target, x)
    assert graph.failed and dispatch.failed and not dispatch.active
    assert calls["body"] == 2 and target.eager == 0
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 0, 0)
    with pytest.raises(RuntimeError, match="restart"):
        graph(target, x)
    assert calls["body"] == 2 and target.eager == 0


def test_recurrent_evidence_uses_graph_safe_ops_and_committed_state(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import model, ordered_graph

    class GuardTensor:
        """Reject tensor-valued indexing while allowing supported device ops."""

        def __init__(self, inner):
            self.inner = inner

        def __getitem__(self, index):
            parts = index if isinstance(index, tuple) else (index,)
            if any(isinstance(part, torch.Tensor) for part in parts):
                raise AssertionError("Tensor-valued indexing is not graph-capture safe")
            return self.inner[index]

        def index_select(self, dim, index):
            return GuardTensor(self.inner.index_select(dim, index))

        def index_copy_(self, dim, index, source):
            self.inner.index_copy_(dim, index, source)
            return self

        def __getattr__(self, name):
            return getattr(self.inner, name)

    conv = torch.zeros((4, 3, 16896), dtype=cpu.BF)
    conv[2].fill_(7.0)
    memory = torch.zeros((4, 24, 64, 128), dtype=torch.float32)
    memory[2].fill_(3.0)
    pool = (GuardTensor(conv), GuardTensor(memory))
    indices = torch.tensor([2], dtype=torch.int64)
    past = torch.randn((3, 16896)).bfloat16()
    states = torch.randn((1, 24, 64, 128))
    output = torch.randn((1, 3072)).bfloat16()

    class Evidence:
        calls = []

        def record_recurrent(self, prefix, conv_state, memory_state, slot):
            self.calls.append((prefix, conv_state.clone(), memory_state.clone(), slot.clone()))

    evidence = Evidence()
    bank = NS(ordered=NS(evidence=evidence))

    def gdp_window(w, p, x, history, initial):
        assert p == "layers.5.attention."
        assert torch.equal(history, torch.full_like(history, 7.0))
        assert torch.equal(initial, torch.full_like(initial, 3.0))
        return output, past, states

    monkeypatch.setattr(model, "gdp_window", gdp_window)
    result = ordered_graph.recurrent_one(bank, "layers.5.", torch.zeros((1, 3072)), pool, indices)
    assert result is output
    assert torch.equal(conv[2], past) and torch.equal(memory[2], states[0])
    assert not conv[0].any() and not conv[1].any() and not conv[3].any()
    assert not memory[0].any() and not memory[1].any() and not memory[3].any()
    assert len(evidence.calls) == 1
    prefix, conv_state, memory_state, slot = evidence.calls[0]
    assert prefix == "layers.5."
    assert torch.equal(conv_state, past) and torch.equal(memory_state, states[0])
    assert slot.shape == (1,) and slot.tolist() == [2]


def test_capture_step_profile_request_lifecycle(monkeypatch, tmp_path):
    import json
    from pathlib import Path

    from vllm_cdna2.models.mistral5_nano import decode_profile as dp

    events = [
        {"ph": "X", "cat": "user_annotation", "name": dp.STEP_LABEL, "ts": 0, "dur": 100},
        {"ph": "X", "cat": "kernel", "name": "gemm_f16", "ts": 10, "dur": 20},
    ]

    class FakeProfile:
        def __init__(self, *, fail=False, payload=None):
            self.fail = fail
            self.payload = payload if payload is not None else events
            self.path = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def export_chrome_trace(self, path):
            self.path = Path(path)
            if self.fail:
                raise RuntimeError("export failed")
            Path(path).write_text(json.dumps({"traceEvents": self.payload}))

    class FakeEngine:
        def __init__(
            self,
            *,
            finish_on_profiled=False,
            abortable=True,
            empty_prefix=0,
            token_mutant=None,
            request_mutant=None,
            abort_tracker=None,
        ):
            self.finish_on_profiled = finish_on_profiled
            self.empty_prefix = empty_prefix
            self.token_mutant = token_mutant
            self.request_mutant = request_mutant
            self.abort_tracker = abort_tracker
            self.token_count = 0
            self.active = False
            self.budget = None
            self.steps = 0
            self.added = []
            self.profiled = False
            self.abort_calls = []
            if not abortable:
                self.abort_request = None

        def add_request(self, tag, inputs, params):
            self.tag = tag
            self.prompt = list(inputs["prompt_token_ids"])
            self.budget = params.max_tokens
            self.added.append((tag, self.prompt, self.budget))
            self.active = True
            self.token_count = 0

        def has_unfinished_requests(self):
            return self.active

        def step(self):
            self.steps += 1
            if not self.active:
                raise AssertionError("step without active request")
            if self.steps <= self.empty_prefix:
                return []
            self.token_count += 1
            if self.finish_on_profiled and self.steps == 4 + self.empty_prefix:
                self.active = False
            elif self.token_count >= self.budget:
                self.active = False
            tokens = [100 + index for index in range(self.token_count)]
            request_id = self.tag if self.request_mutant is None else self.request_mutant
            if self.token_mutant is not None:
                tokens = self.token_mutant(list(tokens))
            return [
                NS(
                    request_id=request_id,
                    prompt_token_ids=self.prompt,
                    finished=not self.active,
                    outputs=[NS(token_ids=tokens)],
                )
            ]

        def abort_request(self, ids):
            self.abort_calls.append(list(ids))
            if self.abort_tracker is not None:
                self.abort_tracker.append(list(ids))
            if getattr(self, "tag", None) in ids:
                self.active = False

    budgets = []
    profile_calls = []
    fail_profile = {"value": False}

    def fake_sampling(cap, *, scored=True):
        assert scored is False
        budgets.append(cap)
        return NS(max_tokens=cap, scored=scored)

    class FakeActivity:
        CPU = "cpu"
        CUDA = "cuda"

    trace_payload = {"value": events}

    class FakeProfiler:
        record_function = staticmethod(lambda _name: __import__("contextlib").nullcontext())

        @staticmethod
        def profile(**_kwargs):
            prof = FakeProfile(fail=fail_profile["value"], payload=trace_payload["value"])
            profile_calls.append(prof)
            return prof

    monkeypatch.setitem(
        sys.modules,
        PACKAGE + "qualification_worker",
        NS(sampling=fake_sampling),
    )
    fake_profiler = FakeProfiler()
    fake_profiler.ProfilerActivity = FakeActivity
    fake_profiler.supported_activities = lambda: [FakeActivity.CPU, FakeActivity.CUDA]
    monkeypatch.setattr(torch, "profiler", fake_profiler)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    resets = []
    engine = FakeEngine()
    prompt = [1, 2, 3, 4]
    summary = dp.capture_step(
        engine, lambda: resets.append(True), "profile-tag", prompt=prompt, max_tokens=16
    )
    assert resets == [True]
    assert budgets == [16] and engine.added == [("profile-tag", prompt, 16)]
    assert engine.steps == 5 and not engine.has_unfinished_requests()
    assert profile_calls and profile_calls[0].path is not None and not profile_calls[0].path.exists()
    assert summary["available"] is True and summary["kernel_count"] == 1
    assert summary["decode_step_verified"] is True
    assert summary["profiled_token_progress"] == 1 and summary["followup"]["verified"] is True
    assert summary["warmup"] == {"output_steps": 3, "empty_steps": 0, "steps": 3}
    dp.validate_profile(summary)

    # Async scheduling fills its batch queue with empty steps before token outputs.
    engine = FakeEngine(empty_prefix=2)
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is True and summary["decode_step_verified"] is True
    assert summary["warmup"] == {"output_steps": 3, "empty_steps": 2, "steps": 5}
    assert engine.steps == 7 and not engine.has_unfinished_requests()

    # A profiled step that finishes the request is valid; finished is not required false.
    engine = FakeEngine(finish_on_profiled=True)
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is True
    assert engine.steps == 4 and not engine.has_unfinished_requests()

    # Without abort_request, cleanup drains the remaining budget before returning.
    engine = FakeEngine(abortable=False)
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=8)
    assert summary["available"] is True
    assert engine.steps == 8 and not engine.has_unfinished_requests()

    # Profile export failure is marked unavailable and still leaves no live request.
    fail_profile["value"] = True
    engine = FakeEngine()
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "export failed" in summary["reason"]
    assert not engine.has_unfinished_requests()
    fail_profile["value"] = False

    # A request ending before the decode step is unavailable, not silently profiled.
    engine = FakeEngine()

    def early_finish():
        engine.steps += 1
        engine.active = False
        return [
            NS(
                request_id=engine.tag,
                prompt_token_ids=engine.prompt,
                finished=True,
                outputs=[NS(token_ids=[100])],
            )
        ]

    engine.step = early_finish
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "before decode step" in summary["reason"]
    assert not engine.has_unfinished_requests()

    # Wrong request, wrong prefix, empty profiled output and no-token progress fail closed.
    aborts = []
    engine = FakeEngine(request_mutant="other", abort_tracker=aborts)
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "Unexpected profiled request output" in summary["reason"]
    assert aborts and not engine.has_unfinished_requests()

    engine = FakeEngine(token_mutant=lambda tokens: [999, *tokens[1:]] if len(tokens) >= 3 else tokens)
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "Unexpected profiled output prefix" in summary["reason"]
    assert not engine.has_unfinished_requests()

    engine = FakeEngine(token_mutant=lambda tokens: tokens[:-1] if len(tokens) >= 4 else tokens)
    summary = dp.capture_step(engine, lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "no token" in summary["reason"]
    assert not engine.has_unfinished_requests()

    # Missing kernels, missing labelling and oversize traces never count as profiles.
    trace_payload["value"] = [
        {"ph": "X", "cat": "user_annotation", "name": dp.STEP_LABEL, "ts": 0, "dur": 100}
    ]
    summary = dp.capture_step(FakeEngine(), lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "labelled" in summary["reason"]
    trace_payload["value"] = [{"ph": "X", "cat": "kernel", "name": "gemm_f16", "ts": 10, "dur": 20}]
    summary = dp.capture_step(FakeEngine(), lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    assert summary["available"] is False and "labelled" in summary["reason"]
    trace_payload["value"] = events
    old_limit = dp.MAX_TRACE_BYTES
    dp.MAX_TRACE_BYTES = 10
    try:
        summary = dp.capture_step(FakeEngine(), lambda: None, "profile-tag", prompt=prompt, max_tokens=16)
    finally:
        dp.MAX_TRACE_BYTES = old_limit
    assert summary["available"] is False and "size" in summary["reason"]


@pytest.mark.parametrize("head", ["off", "cached_fp32"])
def test_router_composes_with_complete_baseline_only(monkeypatch, head):
    monkeypatch.setenv("VLLM_CDNA2_NANO_VOCAB_HEAD", head)

    def validate(fusion=(True, True)):
        candidate.experiment_layout((True,), (0, 0), None, 16, False, fusion)

    validate()
    for partial in ((True, False), (False, True)):
        with pytest.raises(ValueError, match="both conv and RMS"):
            validate(partial)
    for name in ("GRAPH_512", "BATCH_READS", "VOCAB_HEAD", "FINALIST", "INDEX", "MXFP4_FP16", "MXFP4_INT8"):
        with monkeypatch.context() as m:
            m.setenv("VLLM_CDNA2_NANO_" + name, "1")
            with pytest.raises(ValueError, match="standard ordered graph"):
                validate()
    monkeypatch.setenv(candidate.MXFP4_STREAM, "1")
    with pytest.raises(ValueError, match="MXFP4 stream"):
        validate()


@pytest.mark.parametrize("missing", [None, "router", "rms"])
def test_nested_graph_guards_require_both_call_sets(missing):
    fusion = candidate.FusionDispatch(conv=True, rms=True)
    router = ExperimentDispatch(router=True)

    def body(x):
        for name in ("conv", "rms", "router"):
            guard = router if name == "router" else fusion
            for _ in range(guard.expected()[name] - int(name == missing)):
                guard.note(name)
        return x

    combined = fusion.bind(router.bind(body))
    with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        if missing:
            with pytest.raises(ValueError, match="Incomplete"):
                combined(9)
            assert fusion.failed
        else:
            assert combined(9) == 9
            assert fusion.captures == router.captures == 1
            assert router.calls == {"router": 28}
            assert fusion.calls == {"conv": 32, "rms": 32}
    assert not fusion.active and not router.active
