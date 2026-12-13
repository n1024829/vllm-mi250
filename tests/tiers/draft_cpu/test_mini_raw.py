"""Import the locked backend and the unchanged architecture parameters on CPU."""

import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from cdna2 import stage
from cdna2.runtime import verified_site


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    if site := os.environ.get("MINI_PARITY_TEST_SITE"):
        verified_site(Path(site))
        root = Path(site) / "cdna2_inkling"
    else:
        root = tmp_path_factory.mktemp("backend")
        stage.assemble(
            root, 2, "lut-32x128+lut-32x64", stage.read(stage.ROOT / "scripts/mini-mi210-linear.json"), 3
        )
        stage.apply_mini_parity(root)
    stage.check_tree(root, "mini-parity")
    triton = SimpleNamespace(
        jit=lambda fn=None, **kw: fn or (lambda f: f),
        cdiv=lambda a, b: -(-a // b),
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    platform = SimpleNamespace(
        is_cuda=lambda: False, is_rocm=lambda: True, is_device_capability=lambda n: n == 90
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "vllm.platforms", SimpleNamespace(current_platform=platform))
        mp.setitem(
            sys.modules,
            "vllm.triton_utils",
            SimpleNamespace(triton=triton, tldevice=None, tl=SimpleNamespace(constexpr=int)),
        )
        mp.setitem(sys.modules, "vllm.utils.platform_utils", SimpleNamespace(num_compute_units=None))
        yield (
            load_module(root / "ops/attention.py"),
            load_module(Path(__file__).parents[1] / "architecture/test_attention.py"),
        )


@pytest.fixture
def launch(backend, monkeypatch):
    op, _ = backend
    events = []

    class Kernel:
        def __getitem__(self, grid):
            def record(q, k, v, bias, parts, mass, *args, **kw):
                group = kw["GROUP"]
                assert q.size(1) == bias.size(1) == k.size(2) * group == grid[1] * group
                assert args[6:16] == (*q.stride()[:2], *k.stride()[:3], *v.stride()[:3], *bias.stride()[:2])
                assert k.stride(2) == 256 and v.storage_offset() - k.storage_offset() == 128
                events.append((q.size(1), 4 * (parts.numel() + mass.numel())))
                if not q.is_meta:
                    # A distinct value per row and head detects misplaced views.
                    val = (
                        q.float() + (k[0, 0].float() + v[0, 0]).repeat_interleave(group, 0) + bias[:, :, :1]
                    )
                    parts[: len(q)] = val
                    mass[:, : len(q)] = val[:, :, 0].T

            return record

    class Combine:
        def __getitem__(self, grid):
            def record(parts, mass, lse, unused, out, cu, *args, **kw):
                assert kw["RAW"] and grid == out.shape[:2] and out.dtype == lse.dtype == torch.float32
                assert args[-1] == out.stride(0) and args[-2] == lse.stride(0)
                if not out.is_meta:
                    n = int(cu[-1])
                    out[:n] = parts[:n]
                    lse[:, :n] = mass[:, :n]

            return record

    monkeypatch.setattr(op, "_rel_attention_kernel", Kernel())
    monkeypatch.setattr(op, "_split_combine_kernel", Combine())
    return op.rel_attention, events


def test_all_raw_shapes(backend, launch):
    op, fixture = backend
    raw, events = launch
    marks = fixture.test_inkling2_rel_attention.pytestmark
    (cases,) = [m.args[1] for m in marks if m.name == "parametrize" and "scenario" in m.args[0]]
    assert len(cases) == 13 and op._PARTIAL_LIMIT == 2**30
    split = []
    with torch.device("meta"):
        for case in cases:
            h, k, b, window, name = getattr(case, "values", case)
            requests = fixture.SCENARIOS[name]
            n = sum(q for q, _ in requests)
            blocks = math.ceil(max(length for _, length in requests) / b)
            tiles = math.ceil(blocks * b / 64)
            if window is not None:
                tiles = min(tiles, math.ceil(window / 64) + 1)
            events.clear()
            q = torch.empty(n, h, 128, dtype=torch.bfloat16)
            key, value = torch.empty(len(requests) * blocks + 1, b, k, 256, dtype=q.dtype).split(128, -1)
            raw(
                q,
                key,
                value,
                block_table=torch.empty(len(requests), blocks, dtype=torch.int32),
                cache_seqlens=torch.empty(len(requests), dtype=torch.int32),
                cu_seqlens_q=torch.empty(len(requests) + 1, dtype=torch.int32),
                max_seqlen_q=max(a for a, _ in requests),
                softmax_scale=128**-0.5,
                window=-1 if window is None else window,
                sheared_bias=torch.empty(n + 128, h, 1280, dtype=q.dtype),
                out=q.float(),
                lse=torch.empty(h, n),
            )
            assert sum(x for x, _ in events) == h
            assert sum(x for _, x in events) == 4 * n * tiles * h * 129
            assert max(x for _, x in events) <= 2**30
            if len(events) > 1:
                split.append((name, n, tiles, events.copy()))
    assert split == [("prefill", 1837, 24, [(24, 545985792)] * 2)]


def test_bounded_prefill(backend, launch, monkeypatch):
    op, _ = backend
    _, events = launch
    gated = []
    monkeypatch.setattr(op, "gate_sink", lambda raw, *args: gated.append(len(raw)))
    with torch.device("meta"):
        n, h, kv, dim, blocks = 512, 24, 8, 128, 4108
        q = torch.empty(n, h, dim, dtype=torch.bfloat16)
        k, v = torch.empty(blocks + 1, 64, kv, dim * 2, dtype=q.dtype).split(dim, -1)
        gate = q.flatten(1)
        bias = torch.empty(n, h, 1280, dtype=q.dtype)

        def run(requests):
            op.gated_rel_attention(
                q, k, v, bias, gate, gate[:, :h], torch.empty_like(gate),
                block_table=torch.empty(requests, blocks, dtype=torch.int32),
                cache_seqlens=torch.empty(requests, dtype=torch.int32),
                cu_seqlens_q=torch.empty(requests + 1, dtype=torch.int32),
                max_seqlen_q=n, num_actual_tokens=n, softmax_scale=dim**-.5, window=-1,
            )

        run(1)
        assert gated == [128] * 4
        assert events == [(3, 4 * blocks * 128 * 3 * 129)] * 32
        assert max(size for _, size in events) <= 2**30
        # vLLM also warms the decode path with sixteen two-token prompts.
        events.clear()
        gated.clear()
        op.rel_decode_attention(
            q[:32], k, v, bias[:32], gate[:32], gate[:32, :h], torch.empty_like(gate[:32]),
            block_table=torch.empty(16, blocks, dtype=torch.int32),
            cache_seqlens=torch.empty(16, dtype=torch.int32),
            cu_seqlens_q=torch.empty(17, dtype=torch.int32),
            max_query_len=2, num_actual_tokens=32, softmax_scale=dim**-.5, is_local=False,
            num_splits=1,
        )
        assert gated == [32] and events == [(12, 4 * blocks * 32 * 12 * 129)] * 2
        with pytest.raises(ValueError, match="one conversation"):
            run(2)
        monkeypatch.setattr(op, "_PARTIAL_LIMIT", 4 * blocks * 128 * 3 * 129 - 1)
        with pytest.raises(ValueError, match="query tile"):
            run(1)


def test_guard_boundary(backend, launch):
    op, _ = backend
    raw, events = launch
    for delta in (-1, 0):
        assert op._raw_batch(1, 2**30 + delta) == 1
    assert op._raw_batch(2, 2**29 + 1) == 1
    with pytest.raises(ValueError, match="one KV head"):
        op._raw_batch(1, 2**30 + 1)
    with torch.device("meta"):
        for n in (0, 400000):
            q = torch.empty(n, 6, 128, dtype=torch.bfloat16)
            k = torch.empty(1, 16, 1, 128, dtype=q.dtype)
            args = dict(
                block_table=torch.empty(1, 1),
                cache_seqlens=torch.empty(1),
                cu_seqlens_q=torch.empty(2),
                max_seqlen_q=n,
                softmax_scale=1.0,
                window=-1,
                sheared_bias=torch.empty(n, 6, 1280),
                out=q.float(),
                lse=torch.empty(6, n),
            )
            if n:
                with pytest.raises(ValueError, match="one KV head"):
                    raw(q, k, k, **args)
            else:
                raw(q, k, k, **args)
    assert not events


@pytest.mark.parametrize("kv", [2, 3, 5, 8])
@pytest.mark.parametrize("group", [3, 6])
def test_raw_head_views(backend, launch, monkeypatch, kv, group):
    op, _ = backend
    raw, events = launch
    h, n = group * kv, 11
    q = torch.randn(n, h, 128).bfloat16()
    k, v = torch.randn(2, 16, kv, 256).bfloat16().split(128, -1)
    bias = torch.randn(n, h, 1280).bfloat16()

    def run():
        out, lse = torch.full(q.shape, 123.0), torch.full((h, n + 2), 456.0)[:, :n]
        raw(
            q,
            k,
            v,
            block_table=torch.tensor([[0], [0], [1]]),
            cache_seqlens=torch.tensor([4, 0, 5]),
            cu_seqlens_q=torch.tensor([0, 4, 4, 9]),
            max_seqlen_q=5,
            softmax_scale=128**-0.5,
            window=-1,
            sheared_bias=bias,
            out=out,
            lse=lse,
        )
        assert (out[9:] == 123).all() and (lse[:, 9:] == 456).all()
        return out, lse

    whole = run()
    assert len(events) == 1
    for delta in (-1, 0, 1):
        events.clear()
        monkeypatch.setattr(op, "_PARTIAL_LIMIT", 4 * n * h * 129 + delta)
        run()
        assert len(events) == (2 if delta < 0 else 1)
    for size in (1, 2):
        events.clear()
        monkeypatch.setattr(op, "_PARTIAL_LIMIT", size * 4 * n * group * 129)
        grouped = run()
        assert len(events) == math.ceil(kv / size)
        assert all(
            torch.equal(x.view(torch.int32), y.view(torch.int32))
            for x, y in zip(whole, grouped, strict=True)
        )
