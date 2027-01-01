"""One prefill selector per ordered TP1 target, with no decode changes."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate, weights

PACKAGE = "vllm_cdna2.models.mistral5_nano."


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    for key in list(candidate.os.environ):
        if key.startswith("VLLM_CDNA2_NANO_"):
            monkeypatch.delenv(key)
    monkeypatch.delenv("VLLM_CDNA2_MOONCAKE", raising=False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", "1")


@pytest.mark.parametrize(
    "name",
    [
        None,
        "off",
        "mv2",
        "mv4",
        "mv8",
        "mv16",
        "wide16",
        "wide16_expert128",
        "wide16_expert128_qkv",
        "panel2",
        "expert128",
    ],
)
def test_ordered_prefill_dispatch(monkeypatch, name):
    if name:
        monkeypatch.setenv(candidate.PREFILL_KERNEL, name)

    def fake_tables(instance, values, **kwargs):
        instance.writer = list(range(72))
        instance.decay = list(range(32))

    projector = Mock()
    monkeypatch.setattr(candidate.Tables, "__init__", fake_tables)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_mx", NS(projector=projector))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_device", NS(rms=Mock()))
    bank = NS(draft=False, tp=1, tiles=(0, 0), values={}, device="cpu")
    bank.prefill_kernel = "mv4" if name != "mv4" else "off"
    with pytest.raises(ValueError, match="changed during weight loading"):
        candidate.Ordered(bank, prefill=True)
    name = name or "wide16_expert128"
    bank.prefill_kernel = name
    target = candidate.Ordered(bank, prefill=True)
    assert target.prefill_kernel == name
    assert target.mv_tile == (candidate.MV_TILES.get(name, 1))
    options = projector.call_args.kwargs
    assert options["prefill_stream"] is (name in ("expert128", "wide16_expert128", "wide16_expert128_qkv"))
    assert options["prefill_panel"] is (name == "panel2")
    assert options["stream"] is False
    monkeypatch.delenv(candidate.PREFILL_KERNEL, raising=False)

    check_projection_tiles(monkeypatch, target)


def check_projection_tiles(monkeypatch, target):
    name = target.prefill_kernel
    project = Mock()
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_mv", NS(project=project))
    holder = weights.Bank.__new__(weights.Bank)
    torch.nn.Module.__init__(holder)
    holder.serial_projections = False
    holder.ordered = target
    for width in (24, 72, 128, 9216):
        holder.values = {"test.weight": torch.empty(width, 768, device="meta")}
        for count in (1, 16, 17, 512):
            x = torch.empty(count, 768, device="meta")
            holder.linear(x, "test")
            enabled = count > 16 and target.mv_tile > 1
            if name in (
                "wide16",
                "wide16_expert128",
                "wide16_expert128_qkv",
                "wide16_expert128_recurrent",
                "wide16_expert128_recurrent_sparse",
            ):
                assert target.mv_tile == 16
                enabled = enabled and width >= 128
            expected = {"tile_tokens": target.mv_tile} if enabled else {}
            project.assert_called_with(x, holder.values["test.weight"], **expected)


@pytest.mark.parametrize("name", ["", "mv1", "mv32", "mv2,panel2", "true", " expert128"])
def test_invalid_kernel(monkeypatch, name):
    monkeypatch.setenv(candidate.PREFILL_KERNEL, name)
    with pytest.raises(ValueError, match=candidate.PREFILL_KERNEL):
        candidate.prefill_kernel(True, (0, 0), None, 16, False)


def test_prefill_required_and_layout_conflicts(monkeypatch):
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "expert128")
    with pytest.raises(ValueError, match="ordered 4K prefill"):
        candidate.prefill_kernel(False, (0, 0), None, 16, False)
    for args in (((16, 0), None, 16, False), ((0, 0), None, 8, False), ((0, 0), None, 16, True)):
        with pytest.raises(ValueError, match="default expert layout"):
            candidate.prefill_kernel(True, *args)


@pytest.mark.parametrize(
    "flag",
    [
        "VLLM_CDNA2_MOONCAKE",
        "VLLM_CDNA2_NANO_INDEX",
        "VLLM_CDNA2_NANO_VOCAB_HEAD",
        "VLLM_CDNA2_NANO_GRAPH_512",
        "VLLM_CDNA2_NANO_BATCH_READS",
        "VLLM_CDNA2_NANO_FINALIST",
        "VLLM_CDNA2_NANO_MXFP4_FP16",
        candidate.MXFP4_STREAM,
        *candidate.FUSION_FLAGS,
        *candidate.EXPERIMENT_FLAGS,
    ],
)
def test_isolated(monkeypatch, flag):
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "mv2")
    monkeypatch.setenv(flag, "mfma" if flag == "VLLM_CDNA2_NANO_INDEX" else "1")
    with pytest.raises(ValueError, match="isolated"):
        candidate.prefill_kernel(True, (0, 0), None, 16, False)
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "off")
    assert candidate.prefill_kernel(True, (0, 0), None, 16, False) == "off"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("GRAPH_4K", "0"),
        ("GRAPH_512", "1"),
        ("BATCH_READS", "1"),
        ("INDEX", "mfma"),
        ("VOCAB_HEAD", "test"),
        ("FINALIST", "test"),
        ("CONV_SILU", "1"),
        ("GATED_RMS", "1"),
        ("FUSED_ROUTER", "1"),
        ("MXFP4_STREAM", "1"),
        ("MXFP4_FP16", "1"),
        ("MXFP4_INT8", "1"),
    ],
)
def test_implicit_choice_keeps_independent_controls(monkeypatch, flag, value):
    monkeypatch.setenv("VLLM_CDNA2_NANO_" + flag, value)
    assert candidate.prefill_kernel(True, (0, 0), None, 16, False) == "off"


def test_mooncake_keeps_its_prefill_control(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_MOONCAKE", "1")
    assert candidate.prefill_kernel(True, (0, 0), None, 16, False) == "off"
    monkeypatch.setenv("VLLM_CDNA2_MOONCAKE", "0")
    assert candidate.prefill_kernel(True, (0, 0), None, 16, False) == "wide16_expert128"


def test_implicit_choice_and_rollback(monkeypatch):
    for args in (
        ((16, 0), None, 16, False),
        ((0, 0), (8, 8), 16, False),
        ((0, 0), None, 8, False),
        ((0, 0), None, 16, True),
    ):
        assert candidate.prefill_kernel(True, *args) == "off"
    standard = ((0, 0), None, 16, False)
    assert candidate.prefill_kernel(False, *standard) == "off"
    assert candidate.prefill_kernel(True, *standard) == "wide16_expert128"
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "off")
    assert candidate.prefill_kernel(True, *standard) == "off"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("4K", "0"),
        ("GRAPH_4K", "0"),
        ("C4_EAGER", "1"),
        ("C4_GRAPH", "1"),
        ("LONG_CONTEXT", "1"),
        ("CONV_SILU", "1"),
        ("VOCAB_HEAD", "cached_fp32"),
        ("FUSED_ROUTER", "1"),
    ],
)
def test_qkv_prefill_requires_isolated_graph(monkeypatch, flag, value):
    monkeypatch.setenv(candidate.PREFILL_KERNEL, "wide16_expert128_qkv")
    monkeypatch.setenv("VLLM_CDNA2_NANO_" + flag, value)
    with pytest.raises(ValueError):
        candidate.prefill_kernel(True, (0, 0), None, 16, False)


@pytest.mark.parametrize("kernel", ["wide16_expert128", "wide16_expert128_qkv"])
def test_qkv_prefill_dispatch(monkeypatch, kernel):
    project = Mock()
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_mv", NS(project=project))
    holder = weights.Bank.__new__(weights.Bank)
    torch.nn.Module.__init__(holder)
    holder.serial_projections = False
    holder.ordered = NS(mv_tile=16, prefill_kernel=kernel)
    for part, m, k, eligible in [
        ("wq", 3072, 3072, True),
        ("wk", 9216, 3072, True),
        ("wv", 4608, 3072, True),
        ("wo", 3072, 1536, False),
        ("wo_gate", 1536, 3072, False),
        ("indexer.wk", 128, 3072, False),
        ("w_beta", 72, 3072, False),
    ]:
        key = "layers.0.attention." + part
        w = torch.empty(m, k, device="meta", dtype=torch.bfloat16)
        holder.values = {key + ".weight": w}
        for n in (1, 16, 17, 504, 512):
            x = torch.empty(n, k, device="meta", dtype=torch.bfloat16)
            holder.linear(x, key)
            options = {"tile_tokens": 16} if n > 16 and m >= 128 else {}
            if kernel == "wide16_expert128_qkv" and eligible and n > 16:
                options["qkv"] = True
            project.assert_called_with(x, w, **options)


@pytest.mark.parametrize(
    "kernel", ["wide16_expert128", "wide16_expert128_recurrent", "wide16_expert128_recurrent_sparse"]
)
def test_four_prefill_dispatch_and_weight_binding(monkeypatch, kernel):
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", "0")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "1")
    monkeypatch.setenv(candidate.PREFILL_KERNEL, kernel)

    def tables(instance, values, **kwargs):
        instance.writer = list(range(72))
        instance.decay = list(range(32))

    projector = Mock()
    monkeypatch.setattr(candidate.Tables, "__init__", tables)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_mx", NS(projector=projector))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_device", NS(rms=Mock()))
    bank = NS(
        draft=False,
        tp=1,
        tiles=(0, 0),
        values={},
        device="cpu",
        prefill_kernel=kernel,
    )
    ordered = candidate.Ordered(bank, prefill=False)
    assert ordered.mv_tile == 16 and ordered.prefill_kernel == bank.prefill_kernel
    assert not ordered.prefill and ordered.prefill_count == 0
    assert projector.call_args.kwargs["prefill_stream"] and not projector.call_args.kwargs["prefill_panel"]
    check_projection_tiles(monkeypatch, ordered)

    if kernel != "wide16_expert128":
        monkeypatch.setenv(candidate.PREFILL_KERNEL, "wide16_expert128")
        with pytest.raises(ValueError, match="changed during weight loading"):
            candidate.Ordered(bank, prefill=False)
    monkeypatch.delenv(candidate.PREFILL_KERNEL)
    with pytest.raises(ValueError, match="changed during weight loading"):
        candidate.Ordered(bank, prefill=False)
    bank.prefill_kernel = "off"
    restored = candidate.Ordered(bank, prefill=False)
    assert restored.mv_tile == 1 and not restored.prefill and not projector.call_args.kwargs["prefill_stream"]


@pytest.mark.parametrize("kernel", [candidate.C4_RECURRENT, candidate.C4_SPARSE])
def test_recurrence_requires_four_slots(monkeypatch, kernel):
    monkeypatch.setenv(candidate.PREFILL_KERNEL, kernel)
    with pytest.raises(ValueError, match="four-slot"):
        candidate.prefill_kernel(True, (0, 0), None, 16, False)


@pytest.mark.parametrize(
    "kernel", ["wide16_expert128", "wide16_expert128_recurrent", "wide16_expert128_recurrent_sparse"]
)
def test_four_prefill_requires_isolation(monkeypatch, kernel):
    args = (False, (0, 0), None, 16, False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_PREFILL_4K", "0")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_GRAPH", "1")
    for other in (*candidate.MV_TILES, "panel2", "expert128"):
        if other not in (
            "wide16_expert128",
            "wide16_expert128_recurrent",
            "wide16_expert128_recurrent_sparse",
        ):
            monkeypatch.setenv(candidate.PREFILL_KERNEL, other)
            with pytest.raises(ValueError):
                candidate.prefill_kernel(*args)
    monkeypatch.setenv(candidate.PREFILL_KERNEL, kernel)
    assert candidate.prefill_kernel(*args) == kernel
    for flag, value in (
        ("4K", "0"),
        ("GRAPH_4K", "0"),
        ("C4_EAGER", "0"),
        ("C4_GRAPH", "0"),
        ("PREFILL_4K", "1"),
        ("INDEX", "mfma"),
        ("FUSED_ROUTER", "1"),
        ("VOCAB_HEAD", "cached_fp32"),
        ("BATCH_READS", "1"),
        ("CONV_SILU", "1"),
        ("FINALIST", "any"),
    ):
        with monkeypatch.context() as m:
            m.setenv("VLLM_CDNA2_NANO_" + flag, value)
            with pytest.raises(ValueError):
                candidate.prefill_kernel(*args)


def test_four_prefill_limits():
    scheduler = NS(max_num_batched_tokens=512, enable_chunked_prefill=True)
    cfg = NS(model_config=NS(max_model_len=4096), scheduler_config=scheduler)
    candidate.check_four_prefill(cfg)
    for section, key, bad in (
        (cfg.model_config, "max_model_len", 2048),
        (scheduler, "enable_chunked_prefill", False),
        (scheduler, "max_num_batched_tokens", 128),
        (scheduler, "max_num_batched_tokens", 256),
    ):
        current = getattr(section, key)
        setattr(section, key, bad)
        with pytest.raises(ValueError, match="four-slot"):
            candidate.check_four_prefill(cfg)
        setattr(section, key, current)
