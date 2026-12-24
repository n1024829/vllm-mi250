"""Exercise the 4K controller with CPU caches and a frozen capture closure."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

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
    monkeypatch.setattr(dg, "decode_rows", lambda x, maximum: 1 <= len(x) <= maximum)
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
        return ordered_graph.recurrent_rows(bank, "", x, pool, indices)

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


@pytest.fixture
def four(engine):
    t = engine
    t.decode_graph = dg.DecodeGraph(c4=True)
    t.pool = (torch.arange(18.0).reshape(6, 3, 1), torch.arange(6.0).reshape(6, 1))
    t.pages = sparse.Paged(torch.zeros(65, 256, 660, dtype=torch.uint8), False)
    return t


def schedule(t, order, lengths):
    n = len(order)
    t.m = recurrent(1)
    t.m.num_decodes = n
    t.m.non_spec_state_indices_tensor = torch.tensor(order, dtype=torch.int32)
    t.m.non_spec_query_start_loc = torch.arange(n + 1, dtype=torch.int32)
    # Each request owns sixteen pages. vLLM can reorder the table every step.
    table = torch.arange(1, 65, dtype=torch.int32).view(4, 16)[torch.tensor(order) - 1]
    ends = torch.tensor([lengths[i - 1] for i in order], dtype=torch.int32)
    pos = ends.long() - 1
    slots = table[torch.arange(n), pos // 256].long() * 256 + pos % 256
    t.s = sparse.Batch(table, slots, torch.arange(n, dtype=torch.int32), ends, max(ends.tolist()))
    t.s.is_prefilling = torch.zeros(n, dtype=torch.bool)


def test_finalist_c4_activation_keeps_partial_batches_on_ordered_path(four, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import finalist_model as fm

    dispatch = fm.Dispatch(fm.Plan("c4-wide", *fm.PLANS["c4-wide"]))
    four.model.ordered = NS(finalist=dispatch)
    baseline = model.target
    graph = four.decode_graph

    def wrapped(bank, x, lookup, reduce):
        assert dispatch.active == (len(x) == 4)
        if dispatch.active:
            dispatch.calls.update(gdp=128, score=8, mix=8, w1=112, w2=112)
        return baseline(bank, x, lookup, reduce)

    monkeypatch.setattr(model, "target", wrapped)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: graph.body.warm)
    for i, rows in enumerate((4, 4, 1, 1, 3, 3, 4, 4)):
        schedule(four, list(range(1, rows + 1)), [10 + i] * 4)
        graph.logits(four, graph(four, torch.ones(rows, 1)))
        assert not dispatch.active
    assert dispatch.replays == graph.body_replays[4] == 2
    assert graph.body_replays[1] == graph.body_replays[3] == 1


def test_c4_replay_permutation_drain_and_refill(four):
    t = four
    graph = t.decode_graph
    ref = tuple(x.clone() for x in t.pool)
    writes = torch.zeros_like(t.pages.keys[:, :, 0])
    lengths = [123, 255, 2046, 4080]
    for step, order in enumerate(
        [
            [1, 2, 3, 4],
            [3, 2, 4, 1],
            [2, 4, 1, 3],
            [4, 1, 2],
            [2, 1, 4],
            [1, 4],
            [4, 1],
            [1],
            [1],
            [4, 3, 2, 1],
            [2, 1, 3, 4],
            [1, 3, 2, 4],
        ]
    ):
        if step == 9:
            # Newly admitted peers have unrelated histories and page contents.
            for pool in (ref, t.pool):
                for tensor in pool:
                    tensor[2:5].fill_(13)
            lengths[1:] = [31, 130, 256]
        for i in order:
            lengths[i - 1] += 1
        schedule(t, order, lengths)
        x = torch.tensor(order, dtype=torch.float32)[:, None] + 10 * step
        expected = model.gdp(t.model, "", x, ref, t.m)
        writes[t.s.slots // 256, t.s.slots % 256] += 1
        result = graph(t, x)
        assert torch.equal(result, expected)
        assert torch.equal(graph.logits(t, result), t._logits(expected))
        assert all(torch.equal(a, b) for a, b in zip(t.pool, ref))
        assert torch.equal(t.pages.keys[:, :, 0], writes)
    assert not t.eager and graph.replay_count == 7
    assert graph.body_replays == graph.head_replays == {1: 1, 2: 1, 3: 1, 4: 4}


def test_c4_recaptures_body_only_when_longest_request_crosses_bucket(four):
    t = four
    g = t.decode_graph
    for end in (127, 128, 129, 2048, 2049, 4096):
        schedule(t, [2, 3, 1, 4], [end, 8, 13, 5])
        g.logits(t, g(t, torch.ones(4, 1)))
    assert (g.body_replays[4], g.head_replays[4], t.stream.syncs) == (3, 5, 2)
    hidden = g(t, torch.ones(4, 1))
    assert torch.equal(g.logits(t, hidden[:2]), t._logits(hidden[:2]))
    assert g.head_replays[4] == 5


@pytest.mark.parametrize(
    "field,values",
    [
        ("s.is_prefilling", [False, False, True, False]),
        ("s.ends", [8, 8, 0, 8]),
        ("s.requests", [0, 1, 1, 3]),
        ("m.non_spec_state_indices_tensor", [1, 0, 3, 4]),
        ("m.non_spec_query_start_loc", [0, 2, 2, 3, 4]),
        ("m.non_spec_token_indx", [3, 2, 1, 0]),
        ("m.has_initial_state", [True, True, False, True]),
    ],
)
def test_c4_rejects_ineligible_metadata_before_replay(four, field, values):
    t = four
    schedule(t, [1, 2, 3, 4], [8] * 4)
    graph = t.decode_graph
    x = torch.ones(4, 1)
    for _ in range(2):
        graph.logits(t, graph(t, x))
    before = tuple(a.clone() for a in t.pool)
    group, name = field.split(".")
    setattr(getattr(t, group), name, torch.tensor(values))
    graph.logits(t, graph(t, x))
    assert t.eager == 1 and graph.body_replays[4] == graph.head_replays[4] == 1
    assert all(torch.equal(a, b) for a, b in zip(t.pool, before))


@pytest.mark.parametrize("sparse_slots", [True, False])
def test_c4_duplicate_live_writes_never_fall_back(four, sparse_slots):
    t = four
    schedule(t, [1, 2, 3, 4], [8] * 4)
    slots = t.s.slots if sparse_slots else t.m.non_spec_state_indices_tensor
    slots[3] = slots[0]
    with pytest.raises(RuntimeError, match="Duplicate Nano"):
        t.decode_graph(t, torch.ones(4, 1))
    assert not t.eager and not t.pages.keys.any()


def setup_dispatch(engine, monkeypatch, mode):
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    for key, value in performance.flags(mode).items():
        monkeypatch.setenv(key, value)
    ordered = object.__new__(candidate.Ordered)
    ordered.prefill = candidate.prefill_enabled()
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


@pytest.mark.parametrize("end", [127, 128, 129, 2047, 2048, 2049, 4095, 4096])
def test_bucket_and_eager_selection_softmax_parity(engine, end):
    t = engine
    t.s = batch(end, True)
    limit = dg.capacity(t.lookup)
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


@pytest.mark.parametrize("rows", [1, 4])
def test_replay_stream_order_and_output_lifetime(monkeypatch, rows):
    caller, side, graph = Mock(), Mock(), Mock()
    cuda = Mock()
    cuda.Stream.return_value = side
    cuda.current_stream.return_value = caller
    cuda.CUDAGraph.return_value = graph
    cuda.stream.return_value = cuda.graph.return_value = nullcontext()
    monkeypatch.setattr(ordered_graph, "torch", NS(cuda=cuda, bfloat16=torch.bfloat16))
    first, second, third = [
        MagicMock(shape=(rows, 3072), dtype=torch.bfloat16, is_cuda=True) for _ in range(3)
    ]
    for x in (first, second, third):
        x.__len__.return_value = rows
    buf = first.clone.return_value
    buf.shape = first.shape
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


def test_captured_kernel_counts(engine, monkeypatch):
    """Only warmup and capture execute Python. Count a new body separately."""

    class Submission:
        def __init__(self, *, warmup):
            self.warmup = warmup
            self.calls = 0

        def run(self, fn, x):
            if self.warmup:
                self.warmup = False
                return fn(x)
            if not self.calls:
                self.out = fn(x)
            self.calls += 1
            return self.out.clone()

    counts = engine.model.ordered = NS(conv_count=0, rms_count=0, wave64_count=0, softmax_count=0)
    launches = []

    def forward(bank, x, lookup, reduce):
        launches.append(engine.s.maximum)
        counts.conv_count += 32
        counts.wave64_count += 32
        # Deliberately different at warmup and capture to detect stale counts.
        counts.softmax_count += engine.s.maximum
        return x

    monkeypatch.setattr(dg, "Replay", Submission)
    monkeypatch.setattr(model, "target", forward)
    for end in (126, 127, 128, 129, 130, 131):
        engine.s = batch(end)
        engine.decode_graph(engine, torch.ones(1, 1))
    assert launches == [126, 127, 129, 130]
    assert engine.decode_graph.replay_count == 4
    assert counts.conv_count == counts.wave64_count == 6 * 32
    assert counts.rms_count == 0
    assert counts.softmax_count == 126 + 2 * 127 + 129 + 2 * 130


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


def test_graph_writer_replay_and_rollback(four, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import fusion
    from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write

    class Recorded(Frozen):
        """Replay a fixed synthetic input without calling the host writer again."""

        def run(self, fn, x):
            if self.calls:
                self.calls += 1
                return self.output.clone()
            self.output = super().run(fn, x)
            return self.output

    monkeypatch.setattr(dg, "Replay", Recorded)
    t = four
    policy = fusion.parse_policy("c1=b64w1,c4=b128w2")
    graph = dg.DecodeGraph(c4=True, writers=policy)
    policy.clear()
    seen = []
    gains = torch.tensor([[0.5, 0.25, 0.75], [0.75, 0.5, 1.0]])

    def launch(streams, update, gains, *, writer):
        seen.append(writer.name)
        # Reproduce two separate FP32 products and a single BF16 rounding.
        a = torch.mul(streams.float(), gains[1, :, None])
        b = torch.mul(update.float()[:, None], gains[0, :, None])
        return torch.add(a, b).bfloat16()

    monkeypatch.setitem(sys.modules, dg.__package__ + ".ordered_writer", NS(launch=launch))

    def forward(bank, x, lookup, reduce, *, writer=None):
        streams = x[:, None].expand(-1, 3, -1)
        for i in range(72):
            update = (-x.float() + 0.0078125) if i % 2 else x.neg()
            streams = (writer or write)(streams, update, gains)
        return streams

    monkeypatch.setattr(model, "target", forward)
    for n in (4, 2, 3, 1, 4):
        schedule(t, list(range(1, n + 1)), [12] * 4)
        x = torch.arange(n * 3072).reshape(n, 3072).bfloat16()
        expected = forward(None, x, None, None)
        for _ in range(3):
            assert torch.equal(graph(t, x).view(torch.int16), expected.view(torch.int16))
    assert seen == ["b128w2"] * 144 + ["b64w1"] * 144 + ["b128w2"] * 144
    assert graph.writer_counts == {
        1: dict(warmup=72, capture=72, replay=144),
        4: dict(warmup=144, capture=144, replay=288),
    }
    assert graph.body_replays == {1: 2, 2: 2, 3: 2, 4: 4}
    t.s.is_prefilling[1] = True
    assert torch.equal(graph(t, x), expected)
    schedule(t, [1], [8] * 4)
    t.s.slots[0] = -1
    graph(t, x[:1])
    t.s.slots[0] = 2
    t.model.observer = object()
    graph(t, x[:1])
    t.model.observer = None
    rollback = dg.DecodeGraph()
    for _ in range(2):
        rollback(t, x[:1])
    assert rollback.body_replays == {1: 1} and not rollback.writer_counts
    assert len(seen) == 432


def test_incomplete_writer_capture_is_terminal(engine, monkeypatch):
    from vllm_cdna2.models.mistral5_nano import fusion

    g = dg.DecodeGraph(writers=fusion.parse_policy("c1=b64w1"))
    monkeypatch.setitem(sys.modules, dg.__package__ + ".ordered_writer", NS(launch=lambda *a, **k: None))

    counts = iter((72, 71))

    def incomplete(bank, x, lookup, reduce, *, writer):
        for _ in range(next(counts)):
            writer(None, None, None)
        return x

    monkeypatch.setattr(model, "target", incomplete)
    x = torch.ones(1, 1)
    g(engine, x)
    with pytest.raises(RuntimeError, match="Incomplete Nano graph writer"):
        g(engine, x)
    with pytest.raises(RuntimeError, match="restart the engine"):
        g(engine, x)
    assert g.writer_counts[1] == dict(warmup=72, capture=0, replay=0)


def test_writer_trace_live_records_on_cpu(monkeypatch):
    from scripts.nano_graph_writer import Trace

    bank = NS(observer=None)
    engine = NS(step=lambda: None, add_request=None, has_unfinished_requests=None)
    trace = Trace(torch, NS(lm_head=NS(weight=torch.ones(1))), engine)
    idx = torch.tensor([1])
    data = torch.ones(2, 1)
    pages = sparse.Paged(torch.zeros(2, 16, 660, dtype=torch.uint8), False)
    meta = NS(slots=idx)
    residual = torch.ones(1, 3, 1, dtype=torch.bfloat16)
    experts = torch.ones(1, 10, dtype=torch.int32)

    def forward(bank, x, lookup, reduce):
        if bank.observer is not None:
            for i, kind, moe in dg.layers():
                pool, info = ((data, data), idx) if kind == "M" else (pages, meta)
                bank.observer(f"layers.{i}.", kind, residual, experts if moe else None, pool, info)

    monkeypatch.setattr(model, "target", forward)
    with trace.attach(model):
        model.target(bank, None, lambda i: (None, None), None)
        trace.step()
        assert trace.records == []
        for _ in range(2):
            model.target(bank, None, lambda i: (None, idx), None)
            trace.step()
            assert bank.observer is None
            data[1] += 1
        first, second = trace.records
        assert first["state"] != second["state"] and first["residual"] == second["residual"]
        # The graph owns stable tensor references, independent of the host callback.
        pages.keys[0, 1] += 1
        trace.routes[0].zero_()
        trace.tick.add_(1)
        trace.step()
        assert trace.records[-1]["routes"] != second["routes"]
        assert trace.records[-1]["state"] != second["state"]
        trace.tick.add_(2)
        with pytest.raises(ValueError, match="decode count"):
            trace.step()
    assert model.target is forward
