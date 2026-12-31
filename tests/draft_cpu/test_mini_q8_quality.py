"""Small CPU controls for the isolated Mini checkpoint comparison."""

import os
from pathlib import Path

import pytest
import torch

from scripts import mini_q8_quality as study
from scripts.mini_q8_worker import replace, staged
from vllm_cdna2.io import read


@pytest.mark.parametrize(("past", "n"), [(68, 1), (128, 16)])
def test_rank_staging(past, n):
    def data(*shape):
        return torch.randn(*shape).bfloat16()

    q, gate, sinks = data(n, 24, 128), data(n, 3072), data(n, 24)
    bias = data(n + 128, 24, 1280)
    k, v = data(4, 8, 64, 256).transpose(1, 2).split(128, dim=-1)
    out = torch.empty_like(gate)
    meta = dict(
        cache_seqlens=torch.tensor([past + n]),
        num_actual_tokens=n,
        cu_seqlens_q=torch.tensor([0, n]),
        softmax_scale=128**-0.5,
        block_table=torch.tensor([[3, 1, 2]]),
    )
    seen = []

    def launch(x, keys, values, rel, g, s, dest, **kw):
        assert kw["q8"] and kw["num_splits"] == 52 and kw["max_query_len"] == len(x)
        assert x.stride() == (1536, 128, 1)
        assert keys.stride() == values.stride() == (32768, 256, 8192, 1)
        assert keys.data_ptr() + 256 == values.data_ptr()
        assert kw["block_table"].shape == (1, 128)
        end = kw["cache_seqlens"].item() - past
        a = slice(end - len(x), end)
        half = len(seen) // ((n + 7) // 8)
        seen.append((half, end))
        h = slice(half * 12, half * 12 + 12)
        assert torch.equal(x, q[a, h]) and torch.equal(s, sinks[a, h])
        assert torch.equal(rel, bias[a.start : end + 128, h])
        for live, rank in ((k, keys), (v, values)):
            expected = live[[3, 1, 2]].reshape(-1, 8, 128)[: past + end, half * 4 : half * 4 + 4]
            assert torch.equal(rank.reshape(-1, 4, 128)[: past + end], expected)
        dest.copy_(g)
        return "receipt"

    args = q, k, v, bias, gate, sinks, out, meta
    result, receipts = staged(*args, launch, str)
    assert torch.equal(result, gate)
    assert receipts == ["receipt"] * (2 * ((n + 7) // 8))
    with pytest.raises(ValueError, match="Missing Q8v"):
        staged(*args, lambda *a, **kw: None, str)
    meta["block_table"].zero_()
    with pytest.raises(ValueError, match="page map"):
        staged(*args, launch, str)


def test_exact_guard(tmp_path):
    original = torch.zeros(2, 2, dtype=torch.bfloat16)
    candidate = original.clone()
    path = tmp_path / "failure.json"
    replace(original, candidate, path)
    assert not path.exists()
    candidate[0, 1] = -0.0
    with pytest.raises(ValueError, match="differs"):
        replace(original, candidate, path)
    assert read(path)["first"] == [0, 1] and not original.signbit().any()
    candidate[0, 1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        replace(original, candidate, path)


def test_proof():
    visit = dict(n=16, seq=16, launches=4, binaries=["reader"], peak=1)
    scores = dict(rows=16, vocab=200058, sha256="digest")
    calls = [visit] * 8
    assert study.verify([*calls, scores], "q8", [(16, 16)], 16)["launches"] == 32
    for events in (
        calls,
        [*calls, scores, scores],
        [*calls[1:], scores],
        [*calls[1:], dict(visit, launches=0), scores],
    ):
        with pytest.raises(ValueError):
            study.verify(events, "q8", [(16, 16)], 16)
    with pytest.raises(ValueError):
        study.verify([*calls, scores], "restored", [(16, 16)], 16)


def test_disallow_checkout(tmp_path):
    (tmp_path / ".git").touch()
    with pytest.raises(ValueError, match="disposable"):
        study.stage(tmp_path, Path("unused"))


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    module = root / "src/vllm_cdna2/models/inkling2_mini"
    module.mkdir(parents=True)
    target = module / "mini.py"
    target.write_text("        if directory:\n            import torch\n")
    source = tmp_path / "pinned.py"
    source.write_bytes(b"# pinned reader\n")
    monkeypatch.setattr(study, "BASE", study.sha(target))
    monkeypatch.setattr(study, "READER", study.sha(source))
    return root, target, source, module / "q8_reader.py"


@pytest.mark.parametrize("layout", ["missing", "existing", "in-place"])
def test_stage_pinned_reader(archive, layout):
    root, target, source, reader = archive
    if layout != "missing":
        reader.write_bytes(source.read_bytes())
        os.utime(reader, (1_000_000_000, 1_000_000_000))
        before = reader.stat().st_mtime_ns
    study.stage(root, reader if layout == "in-place" else source)
    assert study.sha(reader) == study.READER
    if layout != "missing":
        assert reader.stat().st_mtime_ns == before
    assert target.read_text().count("install_quality(self, vllm_config, Path(directory))") == 1


@pytest.mark.parametrize("bad_input", ["source", "reader"])
def test_stage_rejects_mismatch_before_modifying_archive(archive, bad_input):
    root, target, source, reader = archive
    reader.write_bytes(source.read_bytes())
    (source if bad_input == "source" else reader).write_bytes(b"# unexpected reader\n")
    before = target.read_bytes(), reader.read_bytes()
    with pytest.raises(ValueError, match="Unexpected"):
        study.stage(root, source)
    assert (target.read_bytes(), reader.read_bytes()) == before


def dense(q, k, v, bias, seq):
    """Independent FP64 oracle for the staging transform, before gating or sink."""
    n = len(q)
    pos = torch.arange(seq - n, seq)
    keys = torch.arange(seq)
    scores = torch.einsum("thd,khd->thk", q.double(), k.repeat_interleave(3, dim=1).double()) / 128**0.5
    for i in range(n):
        end = seq - n + min(n, (i // 128 + 1) * 128)
        first = ((end + 127) // 128) * 128 - 1280
        start = max(0, first)
        scores[i, :, start:end] += bias[i, :, start - first : end - first].double()
    p = scores.masked_fill(keys[None, None, :] > pos[:, None, None], -torch.inf).softmax(-1)
    return torch.einsum("thk,khd->thd", p, v.repeat_interleave(3, dim=1).double()).flatten(1).bfloat16()


@pytest.mark.parametrize(
    ("past", "n"), [(64, 1), (127, 1), (129, 1), (128, 16), (0, 136), (1280, 16), (1290, 1), (3932, 1)]
)
def test_dense_repartition(past, n):
    rng = torch.Generator().manual_seed(366)

    def data(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    def cpu(x, keys, values, rel, g, s, dest, **kw):
        end = kw["cache_seqlens"].item()
        ids = kw["block_table"][0, : (end + 31) // 32].long()
        a, b = (t[ids].flatten(0, 1)[:end] for t in (keys, values))
        dest.copy_(dense(x, a, b, rel, end))
        return "dense-cpu-only"

    seq = past + n
    pages = (seq + 63) // 64
    table = torch.randperm(pages, generator=rng)
    q, bias, gate, sinks = data(n, 24, 128), data(n + 128, 24, 1280), data(n, 3072), data(n, 24)
    k, v = data(pages, 8, 64, 256).transpose(1, 2).split(128, dim=-1)
    meta = dict(
        num_actual_tokens=n,
        cache_seqlens=torch.tensor([seq]),
        cu_seqlens_q=torch.tensor([0, n]),
        block_table=table[None],
        softmax_scale=128**-0.5,
    )
    native = dense(q, k[table].flatten(0, 1)[:seq], v[table].flatten(0, 1)[:seq], bias, seq)
    trial, _ = staged(q, k, v, bias, gate, sinks, torch.empty_like(gate), meta, cpu, str)
    assert torch.equal(trial.view(torch.int16), native.view(torch.int16))
