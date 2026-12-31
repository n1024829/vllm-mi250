"""Offline gfx90a code generation and CPU execution of the candidate."""

import pytest


@pytest.mark.parametrize("width", [16, 128])
def test_compile_ordered_softmax(width):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_short_prob import OPTS, _softmax
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY

    src = ASTSource(
        fn=_softmax,
        signature=dict(Score="*fp32", Live="*i1", Out="*fp32"),
        constexprs=dict(N=width, HIGH=_HIGH, LOW=_LOW, POLY=_POLY),
        attrs={(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(3)},
    )
    compiled = triton.compile(
        src, target=GPUTarget("hip", "gfx90a", 64), options=dict(**OPTS, allow_flush_denorm=False)
    )
    assert compiled.asm["hsaco"]
    # A packed reduction here changed 30 FP32 probabilities at width 16.
    assert "call float @llvm.vector.reduce.fadd" not in compiled.asm["llir"]


def test_phase_admission():
    from scripts.nano_short_prob import eligible

    cases = {
        ("cold", 6, 16, 16),
        ("cold", 7, 16, 16),
        ("graph", 1, 16, 128),
    }
    for phase in ("cold", "graph", "verify", None):
        for rows in range(10):
            for heads in (1, 16):
                for width in (16, 32, 128, 2048):
                    assert eligible(phase, (rows, heads, width)) == ((phase, rows, heads, width) in cases)


def test_cpu_fallback():
    import torch

    from scripts.nano_short_prob import probabilities

    for rows, width, phase in ((6, 16, "cold"), (7, 16, "cold"), (1, 128, "graph")):
        x = torch.zeros(rows, 16, width)
        mask = torch.ones(rows, width, dtype=torch.bool)
        y = probabilities(x, mask, phase=phase, reference=lambda score, live: (score, live))
        assert y[0] is x and y[1] is mask


def profile():
    from types import SimpleNamespace as Record

    graph = Record(failed=False, four=False, pending_head=False)
    ops = Record(
        prefill=True,
        prefill_kernel="off",
        fusion=Record(enabled={"conv": True, "rms": True}),
        experiments=Record(router=True, active=False),
    )
    target = Record(
        tp=1,
        draft=False,
        prefill=True,
        context_limit=4096,
        vocab_head_mode="cached_fp32",
        decode_graph=graph,
        model=Record(tp=1, serial_projections=True, ordered=ops),
    )
    cfg = Record(
        scheduler_config=Record(max_num_seqs=2, max_num_batched_tokens=512),
        model_config=Record(max_model_len=4096),
        cache_config=Record(enable_prefix_caching=False),
        num_speculative_tokens=0,
    )
    return target, Record(vllm_config=cfg, has_unfinished_requests=lambda: False)


def test_select_phase_with_rebuilt_dispatch(monkeypatch):
    from types import SimpleNamespace

    from scripts import nano_short_prob as experiment

    target, engine = profile()
    reference = object()
    sentinel = object()
    mask = object()

    def observe(score, live, **kwargs):
        assert score is sentinel and live is mask and kwargs["reference"] is reference
        return kwargs["phase"]

    monkeypatch.setattr(experiment, "probabilities", observe)
    fn = experiment.bind(target, engine, reference=reference)
    assert fn(sentinel, mask) == "cold"
    target.model.ordered.experiments = SimpleNamespace(router=True, active=True)
    assert fn(sentinel, mask) == "graph"
    target.model.ordered.experiments.active = False
    assert fn(sentinel, mask) == "cold"


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("target.tp", 2),
        ("target.draft", True),
        ("target.prefill", False),
        ("target.context_limit", 8192),
        ("target.vocab_head_mode", "off"),
        ("target.decode_graph", None),
        ("target.decode_graph.failed", True),
        ("target.decode_graph.four", True),
        ("target.decode_graph.pending_head", True),
        ("target.model.tp", 2),
        ("target.model.serial_projections", False),
        ("target.model.ordered", None),
        ("target.model.ordered.prefill", False),
        ("target.model.ordered.prefill_kernel", "wide16_expert128_qkv"),
        ("target.model.ordered.fusion", None),
        ("target.model.ordered.fusion.enabled", {"conv": True, "rms": False}),
        ("target.model.ordered.experiments", None),
        ("target.model.ordered.experiments.router", False),
        ("cfg.num_speculative_tokens", 1),
        ("cfg.cache_config.enable_prefix_caching", True),
        ("cfg.kv_transfer_config", object()),
        ("cfg.scheduler_config.max_num_seqs", 1),
        ("cfg.scheduler_config.max_num_batched_tokens", 256),
        ("cfg.model_config.max_model_len", 128),
        ("engine.has_unfinished_requests", lambda: True),
    ],
)
def test_reject_other_profiles(field, invalid):
    from scripts.nano_short_prob import bind

    target, engine = profile()
    root, *path, key = field.split(".")
    obj = {"target": target, "engine": engine, "cfg": engine.vllm_config}[root]
    for part in path:
        obj = getattr(obj, part)
    setattr(obj, key, invalid)
    with pytest.raises(ValueError, match="idle cached Nano"):
        bind(target, engine, reference=None)
