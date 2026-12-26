"""Numerical and fallback contracts for C1 finalist dispatch on CPU."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano import layout
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

PACKAGE = "vllm_cdna2.models.mistral5_nano."
PLAN = fm.Plan("c1", 1, fm.WIDE)


def test_sparse_geometry_masks_poisoned_tail(monkeypatch):
    count = 128
    live_length = 120
    q = torch.ones(1, 16, 256, dtype=torch.bfloat16)
    rows = torch.zeros(1, count, 528, dtype=torch.uint8)
    rows[:, :, :512] = 1
    scales = rows[:, :, 512:].view(torch.float32)
    scales.fill_(0.5)
    scales[:, live_length:] = 1.0e20
    live = torch.arange(count)[None, :] < live_length
    calls = []

    def score(x, values, out, extent, width, **opts):
        assert opts == dict(num_warps=8, num_stages=1, enable_fp_fusion=False)
        assert extent.tolist() == [live_length] and width == count
        calls.append(("score", x.shape, values.shape))
        raw = x.float() @ values[:, :, :256].transpose(1, 2)
        assert raw.max().item() > 1.0e20
        out.copy_(raw)

    def mix(prob, values, out, extent, width, **opts):
        assert opts == dict(num_warps=4, num_stages=1, enable_fp_fusion=False)
        assert extent.tolist() == [live_length] and width == count
        assert torch.isfinite(prob).all() and (prob[:, :, live_length:] == 0).all()
        calls.append(("mix", prob.shape, values.shape))
        out.copy_((prob @ values[:, :, 256:]).bfloat16())

    monkeypatch.setitem(
        sys.modules,
        PACKAGE + "ordered_attention",
        NS(_score={(1, 16): score}, _mix={(1, 16): mix}),
    )
    lut = torch.ones(256, dtype=torch.float32)
    output = fm.sparse(PLAN, q, rows, live, lut)
    expected_softmax = vector_softmax(torch.zeros(1, 16, count), live)
    assert (output == 0.5).all() and torch.isfinite(output).all()
    assert (expected_softmax[:, :, live_length:] == 0).all()
    assert calls == [
        ("score", (1, 16, 256), (1, count, 512)),
        ("mix", (1, 16, count), (1, count, 512)),
    ]
    with pytest.raises(ValueError, match="Unexpected sparse"):
        fm.sparse(PLAN, q, rows, live, lut[:0])


@pytest.mark.parametrize(
    "op,repeat,k,n,tile,waves",
    [
        ("w1", 10, 768, 4096, 32, 2),
        ("w2", 1, 4096, 768, 8, 2),
    ],
)
def test_row_major_expert_binding(monkeypatch, op, repeat, k, n, tile, waves):
    choice = PLAN.choice(op)

    def tensor(*shape):
        return NS(shape=shape, is_cuda=True, is_contiguous=lambda: True)

    calls = []

    def record(*args, **opts):
        calls.append((args[-4:], opts))

    monkeypatch.setitem(
        sys.modules,
        PACKAGE + "ordered_mx",
        NS(_expert_four={(10, n // tile): record}),
    )
    inputs = (
        tensor(10 // repeat, k),
        tensor(512, n, k // 2),
        tensor(512, n, k // 32),
        tensor(1, 10),
        tensor(10, n),
        repeat,
    )
    fm.expert(choice, *inputs, None)
    assert calls == [((k, n, repeat, tile), dict(num_warps=waves, num_stages=1, enable_fp_fusion=False))]
    with pytest.raises(ValueError, match="serial ordered"):
        fm.expert(choice, *inputs, True)
    bad = list(inputs)
    bad[0] = tensor(2, k)
    with pytest.raises(ValueError, match="serial ordered"):
        fm.expert(choice, *bad, None)


def metadata():
    recurrent = NS(
        num_prefills=0,
        num_decodes=1,
        non_spec_state_indices_tensor=torch.tensor([3]),
        spec_state_indices_tensor=None,
        non_spec_order=None,
        non_spec_query_start_loc=torch.tensor([0, 1]),
        non_spec_token_indx=None,
        has_initial_state=torch.tensor([True]),
    )
    sparse_meta = NS(
        table=torch.zeros(1, 4, dtype=torch.int32),
        slots=torch.tensor([7]),
        requests=torch.tensor([0], dtype=torch.int32),
        ends=torch.tensor([12], dtype=torch.int32),
        maximum=16,
        is_prefilling=torch.tensor([False]),
    )
    names = {0: "layer.0", 1: "layer.1"}
    metas = {"layer.0": recurrent, "layer.1": sparse_meta}
    target = NS(names=names)
    context = NS(attn_metadata=metas)
    return target, context, recurrent, sparse_meta


def test_metadata_eligibility_fallback_contracts(monkeypatch):
    monkeypatch.setattr(layout, "layers", lambda: [(0, "M", False), (1, "*", False)])
    target, context, recurrent, sparse_meta = metadata()
    assert fm.metadata_eligible(target, PLAN, context)
    assert not fm.metadata_eligible(target, fm.Plan("c1", 4, fm.WIDE), context)
    assert not fm.metadata_eligible(NS(names={}), PLAN, NS(attn_metadata=None))
    for field, value in (
        ("num_prefills", 1),
        ("num_decodes", 2),
        ("non_spec_state_indices_tensor", torch.tensor([1, 2])),
        ("spec_state_indices_tensor", torch.tensor([1])),
        ("non_spec_query_start_loc", torch.tensor([0])),
        ("non_spec_token_indx", torch.tensor([0, 1])),
        ("has_initial_state", torch.tensor([True, False])),
    ):
        old = getattr(recurrent, field)
        setattr(recurrent, field, value)
        assert not fm.metadata_eligible(target, PLAN, context), field
        setattr(recurrent, field, old)
    for field, value in (
        ("is_prefilling", torch.tensor([True])),
        ("is_prefilling", torch.tensor([False, False])),
        ("table", torch.zeros(2, 4, dtype=torch.int32)),
        ("slots", torch.tensor([7, 8])),
        ("requests", torch.tensor([0, 1], dtype=torch.int32)),
        ("ends", torch.tensor([1], dtype=torch.int32)),
        ("maximum", 4097),
    ):
        old = getattr(sparse_meta, field)
        setattr(sparse_meta, field, value)
        assert not fm.metadata_eligible(target, PLAN, context), field
        setattr(sparse_meta, field, old)
    sparse_meta.maximum = 10
    assert not fm.metadata_eligible(target, PLAN, context)
    sparse_meta.maximum = 16
    assert fm.metadata_eligible(target, PLAN, context)


def test_eligible_requires_cuda_single_row_and_no_graph_or_observer(monkeypatch):
    plan = PLAN
    cpu = torch.zeros(1, 3072, dtype=torch.bfloat16)
    target = NS(decode_graph=None, model=NS(observer=None), names={})
    assert not fm.eligible(target, cpu, plan)
    assert not fm.eligible(target, cpu[:0], plan)
    assert not fm.eligible(target, cpu.float(), plan)
    assert not fm.eligible(NS(decode_graph=object(), model=NS(observer=None)), cpu, plan)
    assert not fm.eligible(NS(decode_graph=None, model=NS(observer=object())), cpu, plan)


def test_selected_dispatch_fallback_and_exact_hooks(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import candidate

    class FakeOrdered:
        def __init__(self, bank, *, prefill):
            self.bank, self.prefill = bank, prefill
            self.project_calls = []
            self.window_calls = []
            self.attend_calls = []
            self.project = self.original_project

        def original_project(self, x, w, s, ids, out, mode, *, repeat=1, routing=None):
            self.project_calls.append((mode, repeat, routing))
            return "control-project"

        def window(self, w, a, x, conv, state):
            self.window_calls.append(len(x))
            return "control-window"

        def attend(self, pages, batch, q, kv, iq, key, weights):
            self.attend_calls.append((pages, batch))
            return "control-attend"

    monkeypatch.setattr(candidate, "Ordered", FakeOrdered)
    selected = fm.ordered(object(), PLAN, prefill=True)
    selected.lut = torch.ones(256)
    dispatch = selected.finalist
    assert selected.prefill is True
    assert dispatch.steps == 0 and not dispatch.active
    assert selected.projection(None, None, None, None, None, "packed", repeat=10) == "control-project"
    assert selected.projection(None, None, None, None, None, "bf16") == "control-project"
    assert selected.window(None, None, [1, 2], None, None) == "control-window"
    assert selected.attend("pages", "batch", None, None, None, None, None) == "control-attend"
    assert selected.project_calls == [("packed", 10, None), ("bf16", 1, None)]
    assert selected.window_calls == [2] and selected.attend_calls == [("pages", "batch")]
    assert dispatch.steps == 0 and not dispatch.active
    assert not hasattr(dispatch, "captures")

    expert_calls, sparse_calls = [], []

    def fake_expert(choice, *args):
        expert_calls.append((choice.op, args[5], args[6]))

    def fake_sparse(plan, q, rows, live, lut):
        sparse_calls.append((plan, q, rows, live, lut))
        return "candidate-attend"

    monkeypatch.setattr(fm, "expert", fake_expert)
    monkeypatch.setattr(fm, "sparse", fake_sparse)
    pages = NS(draft=False, written=[], select=lambda batch, iq, weights: torch.arange(16)[None])
    pages.write = lambda batch, key, kv: pages.written.append((batch, key, kv))
    batch = NS(maximum=16)
    monkeypatch.setattr(
        candidate,
        "gather",
        lambda pages, batch, ids, start, count: (
            torch.zeros(1, count, 528, dtype=torch.uint8),
            torch.ones(1, count, dtype=torch.bool),
        ),
    )
    q = torch.zeros(1, 16, 256, dtype=torch.bfloat16)

    def body():
        for _ in range(32):
            assert selected.window(None, None, [1], None, None) == "control-window"
        for _ in range(28):
            selected.projection(None, None, None, None, None, "packed", repeat=10)
            selected.projection(None, None, None, None, None, "packed", repeat=1)
        result = None
        for _ in range(8):
            result = selected.attend(pages, batch, q, None, None, None, None)
        return result

    assert dispatch.forward(body) == "candidate-attend"
    assert dispatch.receipt()["steps"] == 1 and dispatch.receipt()["calls"] == fm.expected_calls(PLAN)
    assert len(expert_calls) == 56 and len(sparse_calls) == 8
    assert expert_calls[0] == ("w1", 10, None) and expert_calls[1] == ("w2", 1, None)
    assert sparse_calls[0][0] == PLAN and sparse_calls[0][2].shape == (1, 16, 528)
    assert len(pages.written) == 8

    with pytest.raises(ValueError, match="serial GDP"):
        dispatch.forward(lambda: selected.window(None, None, [1, 2], None, None), capture=False)
    assert dispatch.failed
    with pytest.raises(RuntimeError, match="restart"):
        dispatch.forward(body, capture=False)


def test_evidence_hashes_routes_over_255():
    import hashlib

    from vllm_cdna2.models.mistral5_nano import run_finalist_model as runner

    evidence = object.__new__(runner.Evidence)
    evidence.torch = torch
    evidence.route_hash = hashlib.sha256()
    evidence.attention_hash = hashlib.sha256()
    evidence.steps = 0
    evidence._routes = []
    evidence._attention = []

    def body(routes, attention):
        def run():
            evidence._routes.extend(
                torch.tensor([0, 255, 256, 511, 1, 2, 3, 4, 5, 6], dtype=torch.int32) for _ in range(routes)
            )
            evidence._attention.extend(torch.zeros(1, 16, dtype=torch.int32) for _ in range(attention))
            return "result"

        return run

    assert evidence.step(body(28, 8)) == "result"
    assert evidence.steps == 1 and evidence.route_hash.hexdigest()
    with pytest.raises(ValueError, match="Incomplete"):
        evidence.step(body(27, 1))


def test_dispatch_run_metadata_fallback(monkeypatch):
    dispatch = fm.Dispatch(PLAN)
    target, context, *_ = metadata()
    monkeypatch.setattr(layout, "layers", lambda: [(0, "M", False), (1, "*", False)])
    monkeypatch.setattr(fm, "eligible", lambda *_: False)
    calls = []
    assert dispatch.run(target, None, lambda: calls.append(1) or "control") == "control"
    assert calls == [1] and dispatch.steps == 0
    monkeypatch.setattr(fm, "eligible", lambda *_: True)

    def body():
        for op, count in fm.expected_calls(PLAN).items():
            for _ in range(count):
                dispatch.note(op)
        return "selected"

    assert dispatch.run(target, None, body) == "selected"
    assert dispatch.steps == 1 and dispatch.receipt()["calls"] == fm.expected_calls(PLAN)
    with pytest.raises(ValueError, match="graph"):
        dispatch.forward(body, capture=True)
