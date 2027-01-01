"""Small signed-matrix oracle and offline CDNA2 compilation for the Nano experiment."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_narrow_scope():
    from collections import Counter

    from scripts import nano_narrow_panels as narrow
    from scripts import nano_parallel_panels as original
    from vllm_cdna2.models.mistral5_nano.layout import layers, schema

    specs = dict(schema())
    names = [
        f"layers.{layer}.attention.{key}"
        for layer, kind, _ in layers()
        if kind == "*"
        for key in ("wk", "wv", "indexer.wq_b")
    ]
    assert len(names) == 24 and narrow._partials is original._partials and narrow._fold is original._fold
    assert Counter(specs[name + ".weight"][1] for name in names) == narrow.SITES
    for name in names:
        n, k = specs[name + ".weight"][1]
        assert specs[name + ".qscale_weight"][1] == (n, k // 32)
        assert narrow.geometry(n, k) == (8, 256)
    for shape in (*original.SITES, (256, 768), (128, 3072)):
        with pytest.raises(ValueError):
            narrow.geometry(*shape)


def test_boundaries():
    from scripts.nano_parallel_panels import SITES, geometry

    assert sum(SITES.values()) == 80
    expected = {3072: (8, 256), 4096: (11, 288), 12288: (37, 224)}
    for n, k in SITES:
        p, tail = geometry(n, k)
        assert (p, tail) == expected[k]
        assert (p + 2) * n * 4 <= 491520
    for n, k in ((512, 3072), (768, 3072), (3072, 3072), (4096, 4096)):
        with pytest.raises(ValueError):
            geometry(n, k)


@pytest.mark.parametrize(
    "n,k", [(4096, 3072), (3072, 4096), (12288, 3072), (3072, 12288), (256, 3072), (512, 3072)]
)
def test_isa(n, k):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if n <= 512:
        from scripts.nano_narrow_panels import OPTIONS, _fold, _partials, geometry
    else:
        from scripts.nano_parallel_panels import OPTIONS, _fold, _partials, geometry

    p, tail = geometry(n, k)

    def build(fn, signature, **constants):
        attrs = {(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(len(signature))}
        src = ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=attrs)
        binary = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
        isa = binary.asm["amdgcn"]
        assert binary.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
        assert "add_f32" in isa
        assert not re.search(r"^\s*v_(pk_)?(fma|mac|mad|dot|mfma)\S*f32", isa, re.M)
        return isa

    signature = dict(X="*bf16", W="*u8", S="*u8", Scratch="*fp32")
    isa = build(_partials, signature, N=n, K=k, PREFIX=p, TAIL=tail)
    if n <= 512:
        from vllm_cdna2.models.mistral5_nano.parallel_panels import _pair_fold, _pair_partials

        assert "mul_f32" in build(_pair_partials, signature, N=n, K=k, PREFIX=p, TAIL=tail)
        build(_pair_fold, dict(Scratch="*fp32", Y="*bf16"), N=n, COUNT=p + 2)
    assert "mul_f32" in isa
    for out in ("*fp32", "*bf16"):
        build(_fold, dict(Scratch="*fp32", Y=out), N=n, COUNT=p + 2)


def test_panel_oracle():
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": pythonpath},
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    import torch

    from scripts.nano_parallel_panels import _fold, _partials

    assert os.environ["TRITON_INTERPRET"] == "1"
    torch.manual_seed(269)
    n, k = 64, 768
    x = torch.randn(k).bfloat16()
    codes = torch.randint(121, 131, (n, k // 32), dtype=torch.uint8)
    raw = torch.randint(0, 127, (n, k), dtype=torch.uint8) | (
        torch.randint(0, 2, (n, k), dtype=torch.uint8) << 7
    )
    # In FP32, (2**24 + 1) - 2**24 differs from summing the same terms exactly.
    # Place this witness inside one panel, then across three panel boundaries.
    x[[0, 32, 64, 320, 544]] = 1
    raw[:5] = 128
    codes[:5] = 127
    for i, groups in enumerate(([0, 1, 2], [0, 10, 17])):
        for j, byte, code in zip(groups, (56, 56, 184), (151, 127, 151), strict=True):
            raw[i, 32 * j] = byte
            codes[i, j] = code
    raw[2, 0], codes[2, 0] = 1, 10
    raw[3, 0], codes[3, 0] = 126, 246
    weights = raw.view(torch.float8_e4m3fn).float() * torch.exp2(codes.float() - 127).repeat_interleave(32, 1)
    part = torch.zeros(3, n)
    expected = torch.zeros(n)
    for j, (start, stop) in enumerate(((0, 320), (320, 544), (544, 768))):
        for i in range(start, stop):
            part[j] += weights[:, i] * x[i].float()
        expected += part[j]
    assert torch.isfinite(expected).all() and expected[:2].tolist() == [0, 0]
    assert (weights[:2].double() * x.double()).sum(1).tolist() == [1, 1]
    observed = torch.empty_like(part)
    actual = torch.empty_like(expected)
    _partials[(n // 16, 3)](x, raw, codes, observed, n, k, 1, 224)
    _fold[(1,)](observed, actual, n, 3)
    assert torch.equal(part.view(torch.int32), observed.view(torch.int32))
    assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))

    from vllm_cdna2.models.mistral5_nano.parallel_panels import _pair_fold, _pair_partials

    pair = torch.stack((x, x.flip(0)))
    second = torch.empty_like(part)
    second_out = torch.empty_like(expected)
    _partials[(n // 16, 3)](pair[1], raw, codes, second, n, k, 1, 224)
    _fold[(1,)](second, second_out, n, 3)
    partials = torch.full((2, 3, n), torch.nan)
    results = torch.full((2, n), torch.nan)
    _pair_partials[(n // 16, 3, 2)](pair, raw, codes, partials, n, k, 1, 224)
    _pair_fold[(1, 2)](partials, results, n, 3)
    assert torch.equal(torch.stack((part, second)).view(torch.int32), partials.view(torch.int32))
    assert torch.equal(torch.stack((expected, second_out)).view(torch.int32), results.view(torch.int32))


def test_bank_keeps_mx_preparation_and_falls_back_outside_capture(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_launch
    from vllm_cdna2.models.mistral5_nano import parallel_panels
    from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph
    from vllm_cdna2.models.mistral5_nano.weights import MX, Bank

    short = ShortGraph(parallel=True)
    name, (n, k) = short.panel_plan[0]
    weight = torch.empty((n, k), device="meta", dtype=torch.uint8)
    codes = torch.empty((n, k // 32), device="meta", dtype=torch.uint8)
    calls = []

    class Input(torch.Tensor):
        is_cuda = True

    x = torch.empty((1, k), device="meta", dtype=torch.bfloat16).as_subclass(Input)
    shared = object()

    class TestBank:
        stable_cpu = serial_projections = precise_bf16 = False

        def __getitem__(self, key):
            assert key == name + ".weight"
            return MX(weight, codes, "trunc_signed")

    def prepare(value, table, scratch, *, activate, mx):
        assert activate and mx and table is shared and value is x
        calls.append(scratch)

    def launch(value, raw, scales, out, *, mode):
        assert value is calls[-1] and value is not x and mode == "trunc_signed"
        assert raw is weight and scales is codes and out.shape == (1, n)
        calls.append("parallel")
        return (SimpleNamespace(n_spills=0),) * 2

    bank = TestBank()
    bank.ordered = SimpleNamespace(short_graph=short, project=lambda *a: calls.append("original"))
    bank.shared = shared
    monkeypatch.setattr(mistral5_launch, "prepare", prepare)
    monkeypatch.setattr(parallel_panels, "launch", launch)
    for active in (False, True, False):
        short.active = active
        Bank.linear(bank, x, name, activate=True)
    assert calls[1::2] == ["original", "parallel", "original"]
    assert short.panel_calls == 1


def test_verification_dispatch_preserves_preparation_and_serial_fallback(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_launch
    from vllm_cdna2.models.mistral5_nano import parallel_panels
    from vllm_cdna2.models.mistral5_nano.layout import layers
    from vllm_cdna2.models.mistral5_nano.mtp_panels import VerificationPanels
    from vllm_cdna2.models.mistral5_nano.weights import MX, Bank

    class Input(torch.Tensor):
        is_cuda = True

    panels = VerificationPanels()
    calls = []
    prepared = []
    names = [f"layers.{i}.attention." for i, kind, _ in layers() if kind == "*"]
    assert [key for key, _ in panels.plan] == [
        name + site for name in names for site in ("wk", "wv", "indexer.wq_b")
    ]
    shapes = dict(panels.plan)
    shapes[names[0] + "indexer.wk"] = (128, 3072)

    class TestBank:
        stable_cpu = precise_bf16 = False
        serial_projections = batch_mtp_gdp = True
        linear = Bank.linear

        def __getitem__(self, key):
            n, k = shapes[key.removesuffix(".weight")]
            return MX(
                torch.empty((n, k), device="meta", dtype=torch.uint8),
                torch.empty((n, k // 32), device="meta", dtype=torch.uint8),
                "trunc_signed",
            )

    def prepare(value, table, scratch, *, activate, mx):
        assert not activate and mx and value is table
        prepared.append(scratch)

    def launch(value, raw, scales, out, *, mode):
        assert value is prepared[-1] and value is not x and mode == "trunc_signed"
        assert out.shape == (2, len(raw)) and scales.shape == (len(raw), 96)
        calls.append("pair")
        return (SimpleNamespace(n_spills=0),) * 2

    bank = TestBank()
    bank.ordered = SimpleNamespace(project=lambda *a: calls.append("serial"))
    x = torch.empty((2, 3072), device="meta", dtype=torch.bfloat16).as_subclass(Input)
    monkeypatch.setattr(mistral5_launch, "prepare", prepare)
    monkeypatch.setattr(parallel_panels, "launch_verification", launch)

    def run(rows):
        for name, _ in panels.plan:
            bank.linear(rows, name)
        bank.linear(rows, names[0] + "indexer.wk")

    bank.linear(x, panels.plan[0][0])
    for capture in (False, True):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
        panels.forward(bank, run, x)
        assert bank.mtp_panels is None
    assert panels.captures == panels.warmups == 1
    assert calls == ["serial"] * 2 + (["pair"] * 24 + ["serial"] * 2) * 2
    for pattern, fn in (
        ("order", lambda rows: bank.linear(rows, panels.plan[1][0])),
        ("Incomplete", lambda rows: None),
        ("two Nano", lambda rows: bank.linear(rows[:1], panels.plan[0][0])),
        ("binding", lambda rows: panels.forward(bank, run, rows)),
    ):
        with pytest.raises(RuntimeError, match=pattern):
            panels.forward(bank, fn, x)
        assert bank.mtp_panels is None
    bank.linear(x, panels.plan[0][0])
    assert calls[-2:] == ["serial", "serial"]
