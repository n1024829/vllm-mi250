from types import SimpleNamespace as NS

import pytest
import torch

from scripts.nano_c4_fusion import fused_body


@pytest.fixture
def body(monkeypatch):
    x = NS(shape=(4, 3072), dtype=torch.bfloat16, is_cuda=True)
    replay = NS(rows=4, buffer=x, graph=None, calls=0, warmup=True)
    graph = NS(body=replay, head=None, rows=4, four=True, inputs=NS(rows=4, limit=128))
    ordered = NS(prefill=False, convolution="vector")
    bank = NS(ordered=ordered, serial_projections=True)
    target = NS(candidate=True, draft=False, tp=1, prefill=False, decode_graph=graph, model=bank)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return target, replay, x, ordered


@pytest.mark.parametrize("capture", [False, True])
def test_capture_and_restore(body, capture, monkeypatch):
    target, replay, x, ordered = body
    replay.graph = object() if capture else None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)

    def forward(buf):
        assert buf is x
        guard = ordered.fusion
        assert guard.active and guard.conv and guard.rms
        for _ in range(32):
            for _ in range(4):
                guard.note("conv")
                guard.note("rms")
        return buf

    result, calls = fused_body(target, replay, forward, x)
    assert result is x and calls == {"conv": 128, "rms": 128}
    assert not hasattr(ordered, "fusion")


@pytest.mark.parametrize("fault", ["short", "extra", "reordered", "raise", "replace"])
def test_failed_body_never_leaves_a_binding(body, fault):
    target, replay, x, ordered = body

    def forward(buf):
        if fault == "raise":
            raise RuntimeError("capture failed")
        if fault == "reordered":
            ordered.fusion.note("rms")
        for _ in range({"short": 127, "extra": 129}.get(fault, 128)):
            ordered.fusion.note("conv")
            ordered.fusion.note("rms")
        if fault == "replace":
            ordered.fusion = object()

    with pytest.raises((ValueError, RuntimeError)):
        fused_body(target, replay, forward, x)
    assert not hasattr(ordered, "fusion")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("target.tp", 2),
        ("target.draft", True),
        ("target.candidate", False),
        ("target.prefill", True),
        ("bank.serial_projections", False),
        ("ordered.prefill", True),
        ("ordered.convolution", "divide"),
        ("ordered.fusion", object()),
        ("ordered.experiments", object()),
        ("graph.four", False),
        ("graph.body", None),
        ("graph.rows", 1),
        ("inputs.rows", 2),
        ("inputs.limit", 2048),
        ("replay.rows", 1),
        ("replay.calls", 1),
        ("replay.buffer", object()),
        ("replay.graph", object()),
        ("replay.warmup", False),
        ("x.shape", (1, 3072)),
        ("x.is_cuda", False),
        ("x.dtype", torch.float32),
    ],
)
def test_ineligible_body(body, path, value):
    target, replay, x, ordered = body
    graph = target.decode_graph
    owner, key = path.split(".")
    obj = dict(
        target=target,
        graph=graph,
        bank=target.model,
        ordered=ordered,
        inputs=graph.inputs,
        replay=replay,
        x=x,
    )[owner]
    setattr(obj, key, value)
    prior = vars(ordered).copy()
    with pytest.raises((ValueError, RuntimeError)):
        fused_body(target, replay, lambda _: pytest.fail("ineligible body"), x)
    assert vars(ordered) == prior


def test_independent_histories_in_real_row_dispatch(body, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import ordered_graph

    target, replay, x, ordered = body
    slots = torch.tensor([4, 2, 1, 5])
    values = torch.tensor([[10], [20], [30], [40]])
    history = torch.arange(18).reshape(6, 3).clone()
    state = torch.arange(6).reshape(6, 1).clone()
    final_history, final_state = history.clone(), state.clone()

    def single(bank, prefix, row, past, initial):
        assert bank is target.model and row.shape == (1, 1)
        bank.ordered.fusion.note("conv")
        updated = past + row[0]
        bank.ordered.fusion.note("rms")
        return row + initial, updated, initial[None] + row

    monkeypatch.setattr(ordered_graph.model, "gdp_window", single)

    def forward(buf):
        for _ in range(32):
            result = ordered_graph.recurrent_one(target.model, "layer.", values, (history, state), slots)
        return result

    result, _ = fused_body(target, replay, forward, x)
    final_history[slots] += 32 * values
    final_state[slots] += 32 * values
    assert torch.equal(history, final_history)
    assert torch.equal(state, final_state)
    assert torch.equal(result, final_state[slots])
    assert not hasattr(ordered, "fusion")
