"""Exercise the 4K controller with CPU caches and a frozen capture closure."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate, model, ordered_graph, performance, sparse
from vllm_cdna2.models.mistral5_nano import decode_graph as dg
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax


class Frozen:
    """Run warmup once. On replay only the first captured references are visible."""

    def __init__(self, *, warmup):
        assert warmup
        self.warm = False
        self.calls = 0
        self.fn = None

    def run(self, fn, x):
        if not self.warm:
            self.warm = True
            return fn(x)
        self.fn = self.fn or fn
        output = self.fn(x)
        self.calls += 1
        return output


def batch(end, flip=False):
    table = torch.arange(1, 17, dtype=torch.int32)[None]
    if flip:
        table = table.flip(1)
    slot = int(table[0, (end - 1) // 256]) * 256 + (end - 1) % 256
    m = sparse.Batch(
        table,
        torch.tensor([slot]),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([end], dtype=torch.int32),
        end,
    )
    m.is_prefilling = torch.tensor([False])
    return m


def recurrent(slot):
    return NS(
        num_prefills=0,
        num_decodes=1,
        non_spec_state_indices_tensor=torch.tensor([slot]),
        spec_state_indices_tensor=None,
        non_spec_token_indx=None,
        non_spec_query_start_loc=torch.tensor([0, 1]),
        has_initial_state=None,
    )


@pytest.fixture
def engine(monkeypatch):
    stream = NS(syncs=0)
    stream.synchronize = lambda: setattr(stream, "syncs", stream.syncs + 1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(dg, "single_row", lambda x: len(x) == 1)
    monkeypatch.setattr(dg, "Replay", Frozen)
    bank = NS(ordered=object(), serial_projections=True, observer=None)
    target = NS(
        candidate=True,
        tp=1,
        draft=False,
        model=bank,
        reduce=None,
        stream=stream,
        lm_head=NS(weight=torch.tensor([[2.0], [-1.0]])),
        decode_graph=dg.DecodeGraph(),
        pages=sparse.Paged(torch.zeros(17, 256, 660, dtype=torch.uint8), False),
        pool=(torch.zeros(3, 3, 1), torch.zeros(3, 1)),
        s=batch(10),
        m=recurrent(1),
        eager=0,
    )
    kinds = {i: k for i, k, _ in dg.layers()}
    r = next(i for i, k in kinds.items() if k == "M")
    a = next(i for i, k in kinds.items() if k == "*")
    target.lookup = lambda i: (target.pool, target.m) if kinds[i] == "M" else (target.pages, target.s)
    target._logits = lambda x: x @ target.lm_head.weight.T
    target._eager_logits = target._logits

    def step(w, p, x, history, state):
        y = x + state + history[0]
        return y, torch.cat((history[1:], x)), y

    def forward(bank, x, lookup, reduce):
        pool, indices = lookup(r)
        if not isinstance(indices, torch.Tensor):
            target.eager += 1
            return x
        pages, m = lookup(a)
        pages.check(m)
        pages.keys[m.slots // 256, m.slots % 256, 0] += 1
        return ordered_graph.recurrent_one(bank, "", x, pool, indices)

    monkeypatch.setattr(model, "gdp_window", step)
    monkeypatch.setattr(model, "target", forward)
    return target


def test_boundaries_cancellation_and_slot_reuse(engine):
    t = engine
    g = t.decode_graph
    ref = tuple(x.clone() for x in t.pool)
    for i, end in enumerate([126, 127, 128, 129, 130, 2048, 2049, 2050, 4095, 4096]):
        slot = 1 + i % 2
        t.m, t.s = recurrent(slot), batch(end, slot == 2)
        if end == 4095:
            # The scheduler cancels/reuses slot one after an intervening prefill.
            for x in (*t.pool, *ref):
                x[1].fill_(7)
        x = torch.tensor([[float(i + 1)]])
        expected = model.gdp(t.model, "", x, ref, t.m)
        result = g(t, x)
        assert torch.equal(expected, result)
        assert torch.equal(t._logits(expected), g.logits(t, result))
        assert all(torch.equal(a, b) for a, b in zip(t.pool, ref))
        assert int(t.pages.keys.sum()) == i + 1
        assert g.replay_count == i + 1 - sum(end >= v for v in (126, 129, 2049))
    assert t.stream.syncs == 2 and g.head.calls == 9
    assert dg.DecodeGraph().replay_count == 0


def setup_dispatch(engine, monkeypatch, mode):
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    for key, value in performance.flags(mode).items():
        monkeypatch.setenv(key, value)
    ordered = object.__new__(candidate.Ordered)
    ordered.prefill = candidate.prefill_enabled()
    ordered.prefill_kernel = "off"
    ordered.prefill_count = 0
    ordered.lut = None
    engine.model.ordered = ordered
    graph, prefill = performance.MODES[mode]
    if not graph:
        engine.decode_graph = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(Tables, "window", lambda *args, **kw: None)
    package = candidate.__package__ + "."
    monkeypatch.setitem(sys.modules, package + "prefill", NS(recurrent_chunk=object()))
    monkeypatch.setitem(sys.modules, package + "prefill_attention", NS(attention_chunk=lambda *args: None))
    monkeypatch.setitem(sys.modules, package + "ordered_attention", NS(attend_rows=lambda q, *args, **kw: q))
    monkeypatch.setattr(candidate, "gather", lambda *args: (None, None))
    pages = NS(draft=False, write=lambda *args: None, select=lambda m, *args: m.slots)
    x = torch.ones(1, 1)
    if graph:
        engine.decode_graph(engine, x)
        engine.decode_graph(engine, x)
    return ordered, pages, x


@pytest.mark.parametrize("mode", performance.MODES)
def test_warm_screen_dispatch(engine, monkeypatch, mode):
    """Use real routing and counters with CPU caches and stand-in device kernels."""
    ordered, pages, x = setup_dispatch(engine, monkeypatch, mode)
    graph, prefill = performance.MODES[mode]
    for case in performance.CASES:
        name = case.removeprefix("suffix-")
        rows = len(performance.q.CASES[name][1]) + (56 if name != case else 0)
        length = 8 if name != case else 64
        before = performance.counters(engine)
        meta = NS(maximum=rows, slots=range(rows))
        q = torch.zeros(rows, 16, 256)
        for _, kind, _ in dg.layers():
            if kind == "M" and rows > 16:
                ordered.window(None, "", q, None, None)
            if kind == "*":
                ordered.attend(pages, meta, q, None, None, None, None)
        if graph:
            for end in range(rows + 1, rows + length):
                engine.s = batch(end)
                engine.decode_graph(engine, x)
        delta = performance.trial_dispatch(mode, case, length, before, performance.counters(engine))
        assert delta == [graph * (length - 1), 40 * prefill * (rows > 16)]


@pytest.mark.parametrize("mode", performance.MODES)
def test_first_and_warm_4k_dispatch(engine, monkeypatch, mode):
    ordered, pages, x = setup_dispatch(engine, monkeypatch, mode)
    graph, prefill = performance.MODES[mode]
    prompt = len(performance.q.boundaries())
    for cold in (True, False):
        before = performance.counters(engine)
        for start in range(0, prompt, 512):
            rows = min(512, prompt - start)
            meta = NS(maximum=start + rows, slots=range(rows))
            query = torch.empty(rows, 16, 256)
            for _, kind, _ in dg.layers():
                if kind == "M":
                    ordered.window(None, "", query, None, None)
                if kind == "*":
                    ordered.attend(pages, meta, query, None, None, None, None)
        if graph:
            # Reuse the graph with different live pages and recurrent slot.
            engine.m = recurrent(1 if cold else 2)
            for end in range(prompt + 1, 4096):
                engine.s = batch(end, flip=not cold)
                result = engine.decode_graph(engine, x)
                assert torch.equal(engine._logits(result), engine.decode_graph.logits(engine, result))
            assert engine.decode_graph.inputs.limit == 4096
        delta = performance.dispatch(mode, before, performance.counters(engine))
        assert delta == [graph * (6 if cold else 7), 320 * prefill]


def test_prefill_mixed_two_slots_observer_and_invalidation(engine):
    t = engine
    g = t.decode_graph
    x = torch.ones(1, 1)
    g(t, x)
    g(t, x)
    assert g.replay_count == 1
    # No logits call for the cancelled request. A mixed batch must disarm the head.
    for n in (2, 17, 512):
        y = g(t, x.expand(n, 1))
        assert torch.equal(g.logits(t, y), t._logits(y))
    t.s.is_prefilling.fill_(True)
    g(t, x)
    t.s.is_prefilling.fill_(False)
    t.model.observer = object()
    g(t, x)
    t.model.observer = None
    t.s.ends.zero_()
    g(t, x)
    t.s = batch(11)
    t.pool = tuple(tensor.clone() for tensor in t.pool)
    g(t, x)
    assert t.eager == 7 and g.body is None and g.replay_count == 1
    g(t, x)
    g(t, x)
    assert g.replay_count == 2
    t.pages = sparse.Paged(t.pages.cache.clone(), False)
    g(t, x)
    assert g.body is None and t.stream.syncs == 2


def test_failure_after_write_never_reruns(engine, monkeypatch):
    t = engine
    x = torch.ones(1, 1)
    g = t.decode_graph
    g(t, x)
    submit = g.body.run

    def fail(fn, x):
        submit(fn, x)
        raise RuntimeError("after submission")

    monkeypatch.setattr(g.body, "run", fail)
    with pytest.raises(RuntimeError, match="submission"):
        g(t, x)
    with pytest.raises(RuntimeError, match="restart"):
        g(t, x)
    assert not g.replay_count and not t.eager and int(t.pages.keys.sum()) == 2


@pytest.mark.parametrize("end", [127, 128, 129, 511, 512, 513, 2047, 2048, 2049, 4095, 4096])
@pytest.mark.parametrize("medium", [False, True])
def test_bucket_and_eager_selection_softmax_parity(engine, end, medium):
    t = engine
    t.s = batch(end, True)
    limit = dg.capacity(t.lookup, medium=medium)
    if 128 < end <= 512:
        assert limit == (512 if medium else 2048)
    if end == 513:
        assert limit == 2048
    staged = ordered_graph.Buffers(limit).update(t.lookup)
    _, m = next(v for v in staged.values() if isinstance(v[1], sparse.Batch))
    pages = t.pages
    pages.scales.fill_(1)
    pages.keys[:, ::3].fill_(56)
    pages.kv[:, :, 0] = torch.arange(256, dtype=torch.uint8)
    q = torch.ones(1, 4, 128, dtype=torch.bfloat16)
    weights = torch.ones(1, 4, dtype=torch.bfloat16)

    def compute(meta):
        ids = pages.select(meta, q, weights)
        width = min(sparse.TOP, 1 << (meta.maximum - 1).bit_length())
        rows, live = candidate.gather(pages, meta, ids, 0, width)
        scores = rows[:, :, 0].float()[:, None] / 128
        probs = vector_softmax(scores, live)
        return ids, rows[live], probs[0, 0, live[0]]

    for a, b in zip(compute(m), compute(t.s)):
        assert torch.equal(a, b)


def test_replay_stream_order_and_output_lifetime(monkeypatch):
    caller, side, graph = Mock(), Mock(), Mock()
    cuda = Mock()
    cuda.Stream.return_value = side
    cuda.current_stream.return_value = caller
    cuda.CUDAGraph.return_value = graph
    cuda.stream.return_value = cuda.graph.return_value = nullcontext()
    monkeypatch.setattr(ordered_graph, "torch", NS(cuda=cuda, bfloat16=torch.bfloat16))
    first, second, third = [Mock(shape=(1, 3072), dtype=torch.bfloat16, is_cuda=True) for _ in range(3)]
    buf = first.clone.return_value
    warm, captured = Mock(), Mock()
    captured.clone.side_effect = [torch.tensor([3]), torch.tensor([4])]
    fn = Mock(side_effect=[warm, captured])
    replay = ordered_graph.Replay(warmup=True)
    assert replay.run(fn, first) is warm
    assert not replay.calls and not graph.replay.called
    side.wait_stream.assert_called_once_with(caller)
    caller.wait_stream.assert_called_once_with(side)
    warm.record_stream.assert_called_once_with(caller)
    cuda.stream.assert_called_once_with(side)
    previous = replay.run(fn, second)
    cuda.graph.assert_called_once_with(graph, stream=side)
    buf.copy_.assert_called_once_with(second)
    assert replay.run(fn, third).item() == 4 and previous.item() == 3
    buf.copy_.assert_called_with(third)
    assert fn.call_count == 2 and all(call.args == (buf,) for call in fn.call_args_list)
    assert graph.replay.call_count == replay.calls == 2


def test_restart_stream_change_and_head_replacement(engine, monkeypatch):
    t = engine
    g = t.decode_graph
    x = torch.ones(1, 1)
    for _ in range(2):
        g.logits(t, g(t, x))
    assert g.head.calls == g.replay_count == 1
    hidden = g(t, x)
    t.lm_head.weight = torch.tensor([[3.0]])
    assert torch.equal(g.logits(t, hidden), 3 * hidden)
    assert g.head.calls == 1
    g(t, x)
    assert g.head.calls == 0 and g.replay_count == 2
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Mock())
    g(t, x)
    assert t.stream.syncs == 2 and not g.body.calls
    restarted = dg.DecodeGraph()
    restarted(t, x)
    assert restarted.replay_count == 0 and restarted.body is not g.body


@pytest.mark.parametrize("batch_reads", [True, False])
def test_verification_replay_selects_live_snapshot_and_writes_both_rows(engine, monkeypatch, batch_reads):
    t = engine
    g = dg.DecodeGraph(verify=True, batch_reads=batch_reads)
    monkeypatch.setattr(g, "eligible_shape", lambda x: x.shape == (2, 1))
    monkeypatch.setattr(g, "new_replay", lambda: Frozen(warmup=True))
    t.pool = (torch.arange(16.0).view(4, 4, 1), torch.arange(4.0).view(4, 1))
    t.m = NS(
        num_prefills=0,
        non_spec_state_indices_tensor=None,
        spec_query_start_loc=torch.tensor([0, 2]),
        spec_token_indx=torch.tensor([0, 1]),
    )

    def window(bank, prefix, x, history, state):
        states = state + x.cumsum(0)
        return states + history[0], torch.cat([history[1:], x]), states

    monkeypatch.setattr(model, "gdp_window", window)
    for step, (slots, incoming) in enumerate([([1, 2], 1), ([1, 2], 2), ([2, 3], 1), ([2, 3], 2)]):
        t.m.spec_state_indices_tensor = torch.tensor([slots])
        t.m.num_accepted_tokens = torch.tensor([incoming])
        t.s = batch(10 + step)
        t.s.ends = torch.tensor([9 + step, 10 + step], dtype=torch.int32)
        t.s.requests = torch.zeros(2, dtype=torch.int32)
        t.s.slots = torch.cat((t.s.slots - 1, t.s.slots))
        x = torch.tensor([[2.0], [3.0]])
        history = t.pool[0][slots[0], incoming - 1 : incoming + 2].clone()
        state = t.pool[1][slots[incoming - 1]].clone()
        expected, past, states = window(None, "", x, history, state)
        result = g(t, x)
        assert torch.equal(result, expected)
        assert torch.equal(g.logits(t, result), t._eager_logits(expected))
        assert torch.equal(t.pool[0][slots[0]], past)
        assert torch.equal(t.pool[1][slots], states)
    assert g.replay_count == g.head.calls == 3
    t.m.num_accepted_tokens.fill_(3)
    assert torch.equal(g(t, x), x) and t.eager == 1
    assert g.replay_count == 3


@pytest.mark.parametrize("slots", [[0, 1], [1, 1], [1, 3]])
def test_verification_rejects_bad_snapshot_slots(slots):
    meta = NS(
        non_spec_state_indices_tensor=None,
        spec_state_indices_tensor=torch.tensor([slots]),
        spec_token_indx=None,
        spec_query_start_loc=torch.tensor([0, 2]),
        num_accepted_tokens=torch.tensor([1]),
    )
    with pytest.raises(ValueError, match="slots"):
        ordered_graph.verification_slots(meta, 3)


class CaptureReplay:
    """Run warmup once, execute the Python body during capture, then replay its output."""

    def __init__(self, *, warmup, flags=None):
        assert warmup
        self.warm = False
        self.calls = 0
        self.fn = None
        self.output = None
        self.flags = flags

    def run(self, fn, x):
        if not self.warm:
            self.warm = True
            return fn(x)
        if self.fn is None:
            self.fn = fn
            if self.flags is not None:
                self.flags["capturing"] = True
            try:
                self.output = fn(x)
            finally:
                if self.flags is not None:
                    self.flags["capturing"] = False
        self.calls += 1
        return self.output


def fusion_engine(engine, monkeypatch, *, counts=(32, 32), flaky=False):
    flags = {"capturing": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: flags["capturing"])
    monkeypatch.setattr(dg, "Replay", lambda *, warmup: CaptureReplay(warmup=warmup, flags=flags))
    dispatch = candidate.FusionDispatch(conv=True, rms=True)
    engine.model.ordered = NS(fusion=dispatch, prefill=False, prefill_count=0)
    calls = {"body": 0, "active": []}

    def forward(bank, x, lookup, reduce):
        calls["body"] += 1
        calls["active"].append(bank.ordered.fusion.active)
        fusion = bank.ordered.fusion
        if fusion.active:
            conv, rms = counts
            if flaky and calls["body"] > 1:
                conv -= 1
            for _ in range(conv):
                fusion.note("conv")
            for _ in range(rms):
                fusion.note("rms")
        return x

    monkeypatch.setattr(model, "target", forward)
    return dispatch, calls


def test_fusion_bound_only_to_single_row_graph(engine, monkeypatch):
    t = engine
    g = t.decode_graph
    dispatch, calls = fusion_engine(t, monkeypatch)
    x = torch.ones(1, 1)
    assert torch.equal(g(t, x), x)
    assert calls["active"] == [True]
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 0, 0)
    assert dispatch.calls == {"conv": 32, "rms": 32}
    assert g.replay_count == 0
    assert torch.equal(g(t, x), x)
    assert calls["active"] == [True, True]
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 1, 1)
    assert g.replay_count == 1
    # Replay does not execute the Python body or call fusion kernels again.
    assert torch.equal(g(t, x), x)
    assert len(calls["active"]) == 2
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 1, 2)
    assert g.replay_count == 2
    receipt = dispatch.receipt()
    assert not receipt["active"] and not receipt["failed"]
    assert dispatch.calls == {"conv": 32, "rms": 32}

    # Multi-row, observer and prefill fall back to eager control without binding.
    for action in ("multi", "observer", "prefill", "empty"):
        before = dispatch.receipt()
        replays = g.replay_count
        if action == "multi":
            y = g(t, x.expand(2, 1))
            assert y.shape == (2, 1)
        elif action == "observer":
            t.model.observer = object()
            y = g(t, x)
            t.model.observer = None
        elif action == "prefill":
            t.s.is_prefilling.fill_(True)
            y = g(t, x)
            t.s.is_prefilling.fill_(False)
        else:
            ends = t.s.ends.clone()
            t.s.ends.zero_()
            y = g(t, x)
            t.s.ends.copy_(ends)
        if action != "multi":
            assert torch.equal(y, x)
        assert dispatch.receipt() == before and g.replay_count == replays
        assert calls["active"][-1] is False
    assert g.replay_count == 2 and not dispatch.failed
    # Replay resumes after the unsupported eager calls with no new capture.
    assert torch.equal(g(t, x), x)
    assert dispatch.replays == 3 and g.replay_count == 3
    assert dispatch.warmups == dispatch.captures == 1


def test_fusion_failure_during_capture_leaves_graph_failed(engine, monkeypatch):
    t = engine
    g = t.decode_graph
    dispatch, calls = fusion_engine(t, monkeypatch, flaky=True)
    x = torch.ones(1, 1)
    # Warmup succeeds and installs the dispatch.
    assert torch.equal(g(t, x), x)
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 0, 0)
    assert calls["active"] == [True]
    # Capture fails the exact-count gate after partial work.
    with pytest.raises(ValueError, match="Incomplete"):
        g(t, x)
    assert g.failed and dispatch.failed and not dispatch.active
    assert (dispatch.warmups, dispatch.captures, dispatch.replays) == (1, 0, 0)
    assert calls["body"] == 2
    with pytest.raises(RuntimeError, match="restart"):
        g(t, x)
    assert calls["body"] == 2 and not t.eager


def test_off_path_has_no_fusion_dispatch(engine, monkeypatch):
    t = engine
    monkeypatch.setattr(dg, "Replay", CaptureReplay)
    t.model.ordered = NS(prefill=False, prefill_count=0)
    assert not hasattr(t.model.ordered, "fusion")
    x = torch.ones(1, 1)
    t.decode_graph(t, x)
    second = t.decode_graph(t, x)
    assert torch.equal(t.decode_graph(t, x), second)
    assert t.decode_graph.replay_count == 2


@pytest.mark.parametrize("options", [{"verify": 1}, {"verify": 2}, {"zero": True}])
def test_four_slot_graph_rejects_speculative_layouts(options):
    with pytest.raises(ValueError, match="target only"):
        dg.DecodeGraph(four=True, **options)


def test_four_row_partial_drain_and_resume(engine, monkeypatch):
    class Input(torch.Tensor):
        is_cuda = True

    def replay(*, warmup, rows=1):
        assert rows in (1, 4)
        return Frozen(warmup=warmup)

    monkeypatch.setattr(dg, "Replay", replay)
    monkeypatch.setattr(model, "target", lambda bank, x, lookup, reduce: x)
    g = dg.DecodeGraph(four=True)
    engine.pool = (torch.zeros(5, 3, 1), torch.zeros(5, 1))
    engine.m.num_decodes = 4
    engine.m.non_spec_state_indices_tensor = torch.arange(1, 5)
    engine.m.non_spec_query_start_loc = torch.arange(5)
    engine.s = sparse.Batch(
        torch.arange(1, 5, dtype=torch.int32)[:, None],
        torch.arange(1, 5) * 256 + 9,
        torch.arange(4, dtype=torch.int32),
        torch.full((4,), 10, dtype=torch.int32),
        10,
    )
    engine.s.is_prefilling = torch.zeros(4, dtype=torch.bool)
    x = torch.zeros(4, 3072, dtype=torch.bfloat16).as_subclass(Input)
    g(engine, x)
    body = g.body
    assert g.inputs.rows == 4 and body.warm
    for width in (2, 3):
        partial = x[:width]
        assert g(engine, partial) is partial
        assert g.body is body and not g.pending_head and not body.calls
    g(engine, x)
    assert g.body is body and body.calls == 1
    engine.m.non_spec_state_indices_tensor[0] = 2
    with pytest.raises(ValueError, match="recurrent slot"):
        g.inputs.update(engine.lookup)
    engine.m, engine.s = recurrent(1), batch(10)
    g(engine, x[:1])
    assert engine.stream.syncs == 1
    assert g.rows == 1 and g.body is not body and g.body.warm and not g.body.calls


@pytest.mark.parametrize("end, width", [(128, 128), (129, 2048), (2048, 2048), (2049, 4096)])
def test_four_slot_capacity_follows_longest_live_request(engine, end, width):
    engine.m.num_decodes = 4
    engine.m.non_spec_state_indices_tensor = torch.arange(1, 5)
    engine.s = sparse.Batch(
        torch.arange(1, 65, dtype=torch.int32).reshape(4, 16),
        torch.tensor([257, 4353, 8448 + end - 1, 12545]),
        torch.arange(4, dtype=torch.int32),
        torch.tensor([2, 2, end, 2], dtype=torch.int32),
        end,
    )
    engine.s.is_prefilling = torch.zeros(4, dtype=torch.bool)
    assert dg.capacity(engine.lookup, 4) == width
    engine.s.slots[2] = engine.s.slots[1]
    with pytest.raises(ValueError, match="write slots"):
        dg.capacity(engine.lookup, 4)


@pytest.mark.parametrize("width", [2, 3])
def test_snapshot_reuses_dirty_slots_after_each_prefix(width, monkeypatch):
    def window(bank, prefix, x, past, state):
        states = state + x.cumsum(0)
        return states + past[0], torch.cat((past[1:], x)), states

    monkeypatch.setattr(model, "gdp_window", window)
    bank = NS(ordered=NS(window=window))
    x = torch.arange(1, width + 1, dtype=torch.float32)[:, None]
    slots = [3, 1, 2][:width]
    reference = (
        torch.arange(5 * (width + 2), dtype=torch.float32).reshape(5, width + 2, 1),
        torch.arange(5.0)[:, None],
    )
    actual = tuple(t.clone() for t in reference)
    for accepted in [1, width, *range(1, width + 1), 1]:
        meta = NS(
            non_spec_state_indices_tensor=None,
            spec_state_indices_tensor=torch.tensor([slots]),
            spec_token_indx=None,
            spec_query_start_loc=torch.tensor([0, width]),
            num_accepted_tokens=torch.tensor([accepted]),
        )
        indices = ordered_graph.verification_slots(meta, 5, width)
        conv, memory = reference
        past = conv[slots[0], accepted - 1 : accepted + 2].clone()
        states = memory[slots[accepted - 1]].clone() + x.cumsum(0)
        expected = states + past[0]
        conv[slots[0]] = torch.cat((past[1:], x))
        memory[slots] = states
        observed = ordered_graph.recurrent_one(bank, "", x, actual, indices)
        assert torch.equal(expected, observed)
        for left, right in zip(reference, actual, strict=True):
            assert torch.equal(left, right)
        slots = slots[1:] + slots[:1]


def test_packed_validation_rechecks_slots_and_prefill_every_step(engine, monkeypatch):
    graph = dg.DecodeGraph(batch_reads=True)
    x = torch.ones(1, 1)
    original = torch.Tensor.cpu
    copies = []

    def copy(t):
        copies.append(t.numel())
        return original(t)

    monkeypatch.setattr(torch.Tensor, "cpu", copy)
    graph(engine, x)
    engine.m.non_spec_state_indices_tensor.fill_(2)
    graph(engine, x)
    assert graph.replay_count == 1
    engine.m.non_spec_state_indices_tensor.fill_(0)
    graph(engine, x)
    assert engine.eager == 1
    engine.s.is_prefilling.fill_(True)
    graph(engine, x)
    assert engine.eager == 2 and copies == [5] * 4


def test_zero_draft_step_consumes_previous_acceptance(engine, monkeypatch):
    t = engine
    g = dg.DecodeGraph(zero=True)
    t.pool = (torch.arange(16.0).view(4, 4, 1), torch.arange(4.0)[:, None])
    t.m = NS(
        num_prefills=0,
        non_spec_state_indices_tensor=None,
        spec_query_start_loc=torch.tensor([0, 1]),
        spec_token_indx=torch.tensor([0]),
    )
    x = torch.tensor([[3.0]])
    for step, (slots, accepted) in enumerate([([1, 2], 2), ([2, 3], 1), ([3, 1], 2), ([1, 2], 1)]):
        t.m.spec_state_indices_tensor = torch.tensor([slots])
        t.m.num_accepted_tokens = torch.tensor([accepted])
        t.s = batch(10 + step)
        conv, mem = (v.clone() for v in t.pool)
        history = conv[slots[0], accepted - 1 : accepted + 2].clone()
        expected = x + mem[slots[accepted - 1]] + history[0]
        conv[slots[0], :3] = torch.cat([history[1:], x])
        mem[slots[0]] = expected[0]
        result = g(t, x)
        assert torch.equal(result, expected)
        assert torch.equal(g.logits(t, result), t._eager_logits(expected))
        assert torch.equal(t.pool[0], conv) and torch.equal(t.pool[1], mem)
    assert g.replay_count == 3
    t.m.num_accepted_tokens.fill_(3)
    assert torch.equal(g(t, x), x) and t.eager == 1


def test_short_graph_only_groups_the_small_width(engine, monkeypatch):
    from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch
    from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph

    graph = engine.decode_graph
    fusion_engine(engine, monkeypatch)
    ops = engine.model.ordered
    ops.experiments = ExperimentDispatch(router=True)
    ops.short_graph = engine.short_graph = short = ShortGraph()
    fused = model.target
    sequence = []

    def forward(bank, x, lookup, reduce):
        assert ops.experiments.active and ops.fusion.active
        for _ in range(28):
            ops.experiments.note("router")
        sequence.append(short.active)
        if short.active:
            short.calls, short.softmax_calls = 32, 8
        return fused(bank, x, lookup, reduce)

    monkeypatch.setattr(model, "target", forward)
    x = torch.ones(1, 1)
    for end in (126, 127, 128, 129, 130, 131, 5, 6, 7):
        engine.s = batch(end)
        assert torch.equal(graph(engine, x), x)
        graph.logits(engine, x)
        assert not short.active
    assert sequence == [True, True, False, False, True, True]
    assert (short.warmups, short.captures, short.replays) == (2, 2, 4)
    assert graph.replay_count == ops.fusion.replays == ops.experiments.replays == 6


def test_packed_decode_scope(engine, monkeypatch):
    from scripts import nano_packed_decode as study

    pages, meta, q, ids, lut = study.buffers(study.TOP, "cpu")
    engine.pages = pages
    engine.decode_graph.packed_decode = True
    op = engine.model.ordered = object.__new__(candidate.Ordered)
    op.prefill_kernel = "wide16_expert128_qkv"
    op.prefill, op.prefill_count, op.lut = True, 0, lut
    events = []

    def forward(bank, x, lookup, reduce):
        for i, kind, _ in dg.layers():
            if kind == "*":
                pool, m = lookup(i)
                op.attend(pool, m, q, None, None, None, None)
        return x

    def packed(pool, m, query, selected, count, table):
        assert pool is pages and query is q and selected is ids and table is lut
        assert count == study.TOP and m.maximum == 4096
        events.append(("packed", m.ends.item(), m.slots.item()))
        return q

    def gather(pool, m, selected, start, count):
        assert pool is pages and selected.is_set_to(ids) and start == 0
        events.append((count, m.ends.item(), m.slots.item()))
        return None, None

    monkeypatch.setattr(model, "target", forward)
    monkeypatch.setattr(pages, "write", lambda *_: events.append("write"))
    monkeypatch.setattr(pages, "select", lambda *_: events.append("select") or ids)
    package = candidate.__package__ + "."
    monkeypatch.setitem(sys.modules, package + "prefill_attention", NS(attention_chunk=packed))
    monkeypatch.setattr(candidate, "gather", gather)
    monkeypatch.setitem(sys.modules, package + "ordered_attention", NS(attend_rows=lambda *a, **kw: q))
    g = engine.decode_graph
    for i, (end, path) in enumerate(
        [
            (128, 128),
            (2048, 2048),
            (2049, "packed"),
            (2050, "packed"),
            (4096, "packed"),
            (4096, 2048),
            (128, 128),
            (3969, "packed"),
            (4096, 2048),
        ]
    ):
        case = study.Case(study.TOP, end, bool(i % 2))
        slot = case.slot(end - 1)
        engine.s = sparse.Batch(
            torch.tensor([case.table], dtype=torch.int32),
            torch.tensor([slot]),
            meta.requests,
            torch.tensor([end], dtype=torch.int32),
            end,
        )
        engine.s.is_prefilling = torch.tensor([i == 5])
        engine.model.observer = object() if i == 8 else None
        events.clear()
        g(engine, torch.ones(1, 1))
        assert events == ["write", "select", (path, end, slot)] * 8
        assert op._packed_sites is None and op.prefill_count == 0
    assert g.replay_count == 2


def test_packed_decode_guard_cleanup(monkeypatch):
    monkeypatch.setitem(sys.modules, candidate.__package__ + ".ordered_attention", NS(attend_rows=None))
    from scripts import nano_packed_decode as study

    pages, m, q, _, _ = study.buffers(study.TOP, "cpu")
    op = object.__new__(candidate.Ordered)
    op.prefill_kernel = "wide16_expert128_qkv"
    with pytest.raises(RuntimeError, match="eight"):
        op.bind_packed_decode(lambda _: None)(None)
    with pytest.raises(RuntimeError, match="binding"):
        op.bind_packed_decode(op.bind_packed_decode(lambda _: None))(None)
    for field, value in (("index_mode", "mfma"), ("p", 256)):
        with patch.object(pages, field, value), pytest.raises(ValueError, match="scalar"):
            op.bind_packed_decode(lambda _: op.attend(pages, m, q, None, None, None, None))(None)
        assert op._packed_sites is None
