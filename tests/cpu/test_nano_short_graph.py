"""Profile and dispatch checks without a device or imported GPU stack."""

from types import SimpleNamespace as Box

import pytest

from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph, configure


def profile():
    graph = Box(zero=False, four=False, rows=1, medium=False, batch_reads=False)
    return dict(
        value="1",
        target=Box(
            candidate=True,
            draft=False,
            tp=1,
            prefill=True,
            context_limit=4096,
            vocab_head_mode="cached_fp32",
            decode_graph=graph,
        ),
        cfg=Box(
            num_speculative_tokens=0,
            cache_config=Box(enable_prefix_caching=False),
            scheduler_config=Box(max_num_seqs=2, max_num_batched_tokens=512),
            model_config=Box(max_model_len=4096),
        ),
        experiments=(True,),
        fusion=(True, True),
        prefill_kernel="off",
    )


@pytest.mark.parametrize(
    "key,bad",
    [
        ("value", "true"),
        ("target.candidate", False),
        ("target.draft", True),
        ("target.tp", 2),
        ("target.prefill", False),
        ("target.context_limit", 8192),
        ("target.vocab_head_mode", "off"),
        ("target.decode_graph", None),
        ("target.decode_graph.zero", True),
        ("target.decode_graph.four", True),
        ("target.decode_graph.rows", 2),
        ("target.decode_graph.medium", True),
        ("target.decode_graph.batch_reads", True),
        ("cfg.num_speculative_tokens", 1),
        ("cfg.cache_config.enable_prefix_caching", True),
        ("cfg.kv_transfer_config", object()),
        ("cfg.scheduler_config.max_num_seqs", 4),
        ("cfg.scheduler_config.max_num_batched_tokens", 256),
        ("cfg.model_config.max_model_len", 2048),
        ("fusion", (True, False)),
        ("fusion", (False, True)),
        ("experiments", (False,)),
        ("prefill_kernel", "wide16"),
    ],
)
@pytest.mark.parametrize("value", ["1", "panels", "residual", "stream", "fold", "gdp32", "narrow"])
def test_require_cached_router_profile(key, bad, value):
    options = profile()
    options["value"] = value
    assert isinstance(configure(**options), ShortGraph)
    root, *path = key.split(".")
    if path:
        obj = options[root]
        for attr in path[:-1]:
            obj = getattr(obj, attr)
        setattr(obj, path[-1], bad)
    else:
        options[root] = bad
    with pytest.raises(ValueError, match="SHORT_GRAPH"):
        configure(**options)


def test_graph_dispatch_is_local_and_checked():
    short = ShortGraph()
    other = ShortGraph()
    assert len(set(short.windows)) == 32

    def body():
        assert short.active and not other.active and not short.calls
        short.calls, short.softmax_calls = 32, 8
        return 9

    for capture in (False, True):
        assert short.forward(body, capture=capture) == 9
        assert not short.active
    assert (short.warmups, short.captures) == (1, 1)
    with pytest.raises(RuntimeError, match="Nested"):
        short.forward(lambda: short.forward(body, capture=True), capture=True)
    with pytest.raises(RuntimeError, match="Incomplete"):
        short.forward(lambda: None, capture=True)
    assert not short.active and short.captures == 1


@pytest.mark.parametrize("prefix,rows,active", [(0, 1, False), (1, 1, True), (0, 2, True)])
def test_wrong_window_before_kernel(prefix, rows, active):
    short = ShortGraph()
    short.active = active
    with pytest.raises(RuntimeError, match="Unexpected"):
        short.project({}, short.windows[prefix], Box(shape=(rows, 3072)))


def test_require_all_eight_softmax_calls_and_active_graph():
    short = ShortGraph()
    with pytest.raises(RuntimeError, match="Unexpected"):
        short.probabilities(None, None)

    def missing():
        short.calls = 32
        short.softmax_calls = 7

    with pytest.raises(RuntimeError, match="Incomplete"):
        short.forward(missing, capture=True)
    assert not short.captures and not short.active


def test_parallel_panels_only_run_on_the_installed_active_graph(monkeypatch):
    import sys

    from vllm_cdna2.models.mistral5_nano.short_graph import PANEL_SITES

    def launch(x, weight, codes, out, *, mode):
        assert mode == "trunc_signed"
        assert out.shape == (1, weight.shape[0])
        assert codes.shape == (weight.shape[0], weight.shape[1] // 32)
        return Box(n_spills=0), Box(n_spills=0)

    monkeypatch.setitem(sys.modules, "vllm_cdna2.models.mistral5_nano.parallel_panels", Box(launch=launch))
    short = configure(**{**profile(), "value": "panels"})
    control = configure(**profile())
    assert len(short.panel_plan) == 80 and not control.panel_plan
    fallback = object()
    first, shape = short.panel_plan[0]
    assert short.projector(first, Box(shape=shape), fallback) is fallback

    def body():
        assert short.panel_calls == 0
        assert short.projector("other", Box(shape=(256, 3072)), fallback) is fallback
        for name, (n, k) in short.panel_plan:
            assert (n, k) in PANEL_SITES
            w = Box(shape=(n, k))
            codes = Box(shape=(n, k // 32))
            assert control.projector(name, w, fallback) is fallback
            run = short.projector(name, w, fallback)
            run(Box(dtype="bf16"), w, codes, codes, Box(shape=(1, n), dtype="bf16"), "trunc_signed")
        with pytest.raises(RuntimeError, match="order"):
            short.projector(first, Box(shape=shape), fallback)
        short.calls, short.softmax_calls = 32, 8

    for capture in (False, True):
        short.forward(body, capture=capture)
        assert short.panel_calls == 80 and control.panel_calls == 0
    assert (short.warmups, short.captures) == (1, 1)
    assert short.panel_launch_pairs == 160 and control.panel_launch_pairs == 0


@pytest.mark.parametrize("fault", ["missing", "order", "partial spill", "fold spill", "codes"])
def test_failed_panel_capture_does_not_count_or_stay_active(monkeypatch, fault):
    import sys

    def launch(*args, **kwargs):
        return Box(n_spills=int(fault == "partial spill")), Box(n_spills=int(fault == "fold spill"))

    monkeypatch.setitem(sys.modules, "vllm_cdna2.models.mistral5_nano.parallel_panels", Box(launch=launch))
    short = ShortGraph(parallel=True)

    def body():
        short.calls, short.softmax_calls = 32, 8
        if fault == "missing":
            return
        name, shape = short.panel_plan[0]
        w, codes = Box(shape=shape), object()
        row = Box(dtype="bf16")
        run = short.projector("wrong" if fault == "order" else name, w, None)
        run(row, w, codes, object() if fault == "codes" else codes, row, "trunc_signed")

    with pytest.raises(RuntimeError, match="Incomplete|order|spilled|Unexpected"):
        short.forward(body, capture=True)
    assert not short.captures and not short.panel_calls and not short.active


def test_residual_requires_panels_and_a_complete_pass():
    with pytest.raises(ValueError, match="parallel panels"):
        ShortGraph(residual=True)
    short = configure(**{**profile(), "value": "residual"})
    assert short.residual and len(short.panel_plan) == 80
    short.residual_counts = (72, 101, 72)

    def skip_residual():
        short.calls, short.softmax_calls, short.panel_calls = 32, 8, 80

    with pytest.raises(RuntimeError, match="Incomplete"):
        short.forward(skip_residual, capture=True)
    assert short.residual_counts is None and not short.captures and not short.active


def test_streaming_is_local_to_a_complete_short_pass(monkeypatch):
    import sys

    def projector(*, experts, four, stream, expert_dispatch):
        assert experts and four and stream

        def project():
            expert_dispatch["stream"] += 1

        return project

    with pytest.raises(ValueError, match="residual"):
        ShortGraph(parallel=True, stream=True)
    monkeypatch.setitem(sys.modules, "vllm_cdna2.models.mistral5_nano.ordered_mx", Box(projector=projector))
    short = configure(**{**profile(), "value": "stream"})
    control = configure(**{**profile(), "value": "residual"})
    assert len(set(short.experts)) == 28 and not control.experts
    args = (Box(shape=(1, 768)), Box(shape=(1, 10)), Box(shape=(1, 10)), None)

    def body(missing=False):
        short.calls, short.softmax_calls, short.panel_calls = 32, 8, 80
        short.residual_counts = (72, 101, 72)
        for i, prefix in enumerate(short.experts):
            project = short.expert_projector(prefix, *args)
            project()
            if i != 27 or not missing:
                project()

    with pytest.raises(RuntimeError, match="Incomplete"):
        short.forward(lambda: body(missing=True), capture=True)
    assert not short.captures and not short.active
    for capture in (False, True):
        short.forward(body, capture=capture)
        assert not control.stream_dispatch and short.stream_dispatch == {"stream": 56}
    with pytest.raises(RuntimeError, match="dispatch"):
        short.expert_projector(short.experts[0], *args)
    for index, bad in enumerate(
        [short.experts[1], Box(shape=(2, 768)), Box(shape=(2, 10)), Box(shape=(1, 9)), ()]
    ):
        inputs = [short.experts[0], *args]
        inputs[index] = bad
        with pytest.raises(RuntimeError, match="dispatch"):
            short.forward(lambda: short.expert_projector(*inputs), capture=True)
    assert not short.active and short.captures == 1


def test_fold_requires_stream_and_all_ordered_routes():
    with pytest.raises(ValueError, match="expert streaming"):
        ShortGraph(parallel=True, residual=True, fold=True)
    short = configure(**{**profile(), "value": "fold"})

    def incomplete():
        short.calls, short.softmax_calls, short.panel_calls = 32, 8, 80
        short.residual_counts = (72, 101, 72)
        short.expert_calls = 28
        short.stream_dispatch["stream"] = 56

    with pytest.raises(RuntimeError, match="Incomplete"):
        short.forward(incomplete, capture=True)
    with pytest.raises(RuntimeError, match="stream dispatch"):
        short.forward(lambda: short.expert_projector(short.experts[0], None, None, None, None), capture=True)
    assert not short.captures and not short.active


def test_prefetch_requires_complete_folded_graph():
    with pytest.raises(ValueError, match="folded router"):
        ShortGraph(gdp32=True)
    short = configure(**{**profile(), "value": "gdp32"})
    assert short.gdp32 and short.fold and short.residual and len(short.experts) == 28
    assert not configure(**{**profile(), "value": "fold"}).gdp32

    def incomplete():
        short.calls, short.softmax_calls = 32, 8
        short.panel_calls = 80
        short.residual_counts = (72, 101, 72)
        short.expert_calls = short.router_calls = 28
        short.stream_dispatch["stream"] = 56
        short.prefetch_calls = 31

    with pytest.raises(RuntimeError, match="Incomplete"):
        short.forward(incomplete, capture=True)
    assert not short.active and not short.captures


def test_narrow_scope_and_order(monkeypatch):
    import sys

    from vllm_cdna2.models.mistral5_nano.layout import layers

    with pytest.raises(ValueError, match="GDP prefetch"):
        ShortGraph(narrow=True)
    graph = configure(**{**profile(), "value": "narrow"})
    base = configure(**{**profile(), "value": "gdp32"})
    small = [(name, shape) for name, shape in graph.panel_plan if shape[0] <= 512]
    assert len(graph.panel_plan) == 104
    assert tuple(row for row in graph.panel_plan if row not in small) == base.panel_plan
    assert small == [
        (f"layers.{i}.attention.{key}", (n, 3072))
        for i, kind, _ in layers()
        if kind == "*"
        for key, n in (("wk", 256), ("wv", 256), ("indexer.wq_b", 512))
    ]
    seen = []

    def record(kind):
        def run(*args, **kwargs):
            seen.append(kind)
            return Box(n_spills=0), Box(n_spills=0)

        return run

    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.mistral5_nano.parallel_panels",
        Box(launch=record("wide"), launch_narrow=record("narrow")),
    )
    graph.active = base.active = True
    assert graph.projector("layers.5.gate", Box(shape=(512, 3072)), None) is None
    with pytest.raises(RuntimeError, match="order"):
        graph.projector(small[0][0], Box(shape=small[0][1]), None)
    for name, shape in graph.panel_plan:
        weight = Box(shape=shape)
        if shape[0] <= 512:
            assert base.projector(name, weight, None) is None
        row = Box(dtype="bf16")
        codes = object()
        graph.projector(name, weight, None)(row, weight, codes, codes, row, "trunc_signed")
        assert seen[-1] == ("narrow" if shape[0] <= 512 else "wide")
    assert graph.panel_calls == 104 and seen.count("narrow") == 24


def test_packed_vocabulary_is_narrow_only(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import vocab_head

    monkeypatch.setenv(vocab_head.FLAG, "packed_bf16")
    options = profile()
    options["target"].vocab_head_mode = vocab_head.options()
    assert options["target"].vocab_head_mode == vocab_head.PACKED_BF16
    with pytest.raises(ValueError):
        vocab_head.check_mode(vocab_head.PACKED_BF16)
    for value in ("1", "panels", "residual", "stream", "fold", "gdp32"):
        options["value"] = value
        with pytest.raises(ValueError):
            configure(**options)
    options["value"] = "narrow"
    assert configure(**options).narrow
    options["cfg"].num_speculative_tokens = 1
    with pytest.raises(ValueError):
        configure(**options)
