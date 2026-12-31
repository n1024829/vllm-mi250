"""Import the locked backend and the unchanged architecture parameters on CPU."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.catalog import DATA


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    root = DATA.parent / "kernels/common/attention"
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
            load_module(root / "parity.py"),
            load_module(Path(__file__).parents[1] / "gpu/test_attention.py"),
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
                    val = q.float() + (k[0, 0].float() + v[0, 0]).repeat_interleave(group, 0) + bias[:, :, :1]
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
                q,
                k,
                v,
                bias,
                gate,
                gate[:, :h],
                torch.empty_like(gate),
                block_table=torch.empty(requests, blocks, dtype=torch.int32),
                cache_seqlens=torch.empty(requests, dtype=torch.int32),
                cu_seqlens_q=torch.empty(requests + 1, dtype=torch.int32),
                max_seqlen_q=n,
                num_actual_tokens=n,
                softmax_scale=dim**-0.5,
                window=-1,
            )

        run(1)
        assert gated == [128] * 4
        assert events == [(3, 4 * blocks * 128 * 3 * 129)] * 32
        assert max(size for _, size in events) <= 2**30
        # vLLM also warms the decode path with sixteen two-token prompts.
        events.clear()
        gated.clear()
        op.rel_decode_attention(
            q[:32],
            k,
            v,
            bias[:32],
            gate[:32],
            gate[:32, :h],
            torch.empty_like(gate[:32]),
            block_table=torch.empty(16, blocks, dtype=torch.int32),
            cache_seqlens=torch.empty(16, dtype=torch.int32),
            cu_seqlens_q=torch.empty(17, dtype=torch.int32),
            max_query_len=2,
            num_actual_tokens=32,
            softmax_scale=dim**-0.5,
            is_local=False,
            num_splits=1,
        )
        assert gated == [32] and events == [(12, 4 * blocks * 32 * 12 * 129)] * 2
        with pytest.raises(ValueError, match="cache length"):
            op.gated_rel_attention(
                q,
                k,
                v,
                bias,
                gate,
                gate[:, :h],
                torch.empty_like(gate),
                block_table=torch.empty(1, blocks, dtype=torch.int32),
                cache_seqlens=torch.empty(2, dtype=torch.int32),
                cu_seqlens_q=torch.empty(2, dtype=torch.int32),
                max_seqlen_q=n,
                num_actual_tokens=n,
                softmax_scale=dim**-0.5,
                window=-1,
            )
        monkeypatch.setattr(op, "_PARTIAL_LIMIT", 4 * blocks * 128 * 3 * 129 - 1)
        with pytest.raises(ValueError, match="query tile"):
            run(1)


def test_bounded_prefill_multiple_conversations(backend, monkeypatch):
    op, _ = backend
    nt, heads, kv, dim = 600, 6, 2, 128
    q = torch.arange(nt, dtype=torch.float32)[:, None, None].expand(nt, heads, dim).contiguous()
    tokens = q[:, 0, 0].clone()
    key_cache = torch.empty(3, 64, kv, dim, dtype=torch.float32)
    bias = torch.empty(nt, heads, 1280, dtype=torch.float32)
    bias[:, :, 0] = tokens[:, None]
    gate = tokens[:, None].expand(nt, heads * dim).contiguous()
    sinks = tokens[:, None].expand(nt, heads).contiguous()
    block_table = torch.tensor([[0], [1], [2]], dtype=torch.int32)
    cache_seqlens = torch.tensor([100, 0, 900], dtype=torch.int32)
    # The middle conversation has zero queries; tokens from cu[-1] on are
    # padded graph rows and must not reach the kernel or leak NaNs.
    cu_seqlens_q = torch.tensor([0, 100, 100, 500], dtype=torch.int32)
    for tensor in (q, bias, gate, sinks):
        tensor[500:] = float("nan")
    monkeypatch.setattr(op, "_PARTIAL_LIMIT", 500_000)

    calls = []

    def fake_rel_attention(
        q_part,
        key,
        value,
        *,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_seqlen_q,
        softmax_scale,
        window,
        sheared_bias,
        out,
        lse,
    ):
        assert q_part.shape[0] == sheared_bias.shape[0] == out.shape[0] == lse.shape[1]
        assert torch.equal(q_part[:, 0, 0], sheared_bias[:, 0, 0])
        out.zero_()
        out[:, 0, 0] = q_part[:, 0, 0]
        calls.append(
            dict(
                n=q_part.shape[0],
                first=float(q_part[0, 0, 0]),
                last=float(q_part[-1, 0, 0]),
                table=block_table[:, 0].tolist(),
                cache=cache_seqlens.tolist(),
                cu=cu_seqlens_q.tolist(),
                max_seqlen_q=max_seqlen_q,
            )
        )

    def fake_gate_sink(raw, gate_part, lse, sinks_part, result_part):
        assert gate_part.shape[0] == sinks_part.shape[0] == result_part.shape[0] == raw.shape[0]
        assert torch.equal(gate_part[:, 0], raw[:, 0, 0])
        assert torch.equal(sinks_part[:, 0], raw[:, 0, 0])
        result_part[:, :] = raw[:, 0, 0:1]

    monkeypatch.setattr(op, "rel_attention", fake_rel_attention)
    monkeypatch.setattr(op, "gate_sink", fake_gate_sink)
    expected_calls = [
        dict(n=100, first=0.0, last=99.0, table=[0], cache=[100], cu=[0, 100], max_seqlen_q=100),
        dict(n=256, first=100.0, last=355.0, table=[2], cache=[756], cu=[0, 256], max_seqlen_q=256),
        dict(n=144, first=356.0, last=499.0, table=[2], cache=[900], cu=[0, 144], max_seqlen_q=144),
    ]
    expected = torch.cat([tokens[:500], torch.zeros(nt - 500)])

    for decode in (False, True):
        calls.clear()
        result = torch.full((nt, heads * dim), -7.0, dtype=torch.float32)
        if decode:
            op.rel_decode_attention(
                q,
                key_cache,
                value_cache=key_cache,
                rel_logits=bias,
                gate=gate,
                sinks=sinks,
                out=result,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_query_len=400,
                num_actual_tokens=nt,
                softmax_scale=dim**-0.5,
                is_local=False,
                num_splits=1,
            )
        else:
            op.gated_rel_attention(
                q,
                key_cache,
                key_cache,
                bias,
                gate,
                sinks,
                result,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=400,
                num_actual_tokens=nt,
                softmax_scale=dim**-0.5,
                window=-1,
            )
        assert calls == expected_calls
        assert torch.equal(result[:, 0], expected)
        assert torch.equal(result, expected[:, None].expand_as(result))
        assert not result.isnan().any()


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
            torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(whole, grouped, strict=True)
        )
