"""Offline controller arithmetic and capture rehearsal. No simulated speed results."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from scripts import loop_down_device as trial, verifier_harness as h
from scripts.fusion_reference import bf
from scripts.loop_down import K, LAYERS, N, SHORTLIST, STREAMS, WIDTHS
from scripts.loop_down_cpu import inputs, oracle


def test_order_and_row_boundaries():
    x = bf(np.ones((1, 2, 8), np.float32))
    w = bf([[[2**25, 1, 0, 0, -(2**25), 1, 0, 0]]])
    np.testing.assert_array_equal(oracle(x, w), np.ones((1, 2, 1), np.float32))
    np.testing.assert_array_equal(oracle(x, w, 2), np.zeros((1, 2, 1), np.float32))
    with pytest.raises(ValueError):
        oracle(x, w, 3)
    pairs = inputs(6)
    assert pairs.shape == (4, 16, K) and pairs.dtype == np.uint16
    np.testing.assert_array_equal(pairs, inputs(6))
    assert not np.array_equal(pairs, inputs(7))


def test_lane_map_is_bijective():
    for bk in (64, 128, 256):
        off = np.arange(16 * bk)
        row = off // 4 % 16
        k = off // 64 * 4 + off % 4
        address = row * K + k
        restored = address.reshape(-1, 16, 4).transpose(1, 0, 2).reshape(16, bk)
        np.testing.assert_array_equal(restored, np.arange(16)[:, None] * K + np.arange(bk))
        assert (address + K - bk).max() == 16 * K - 1


@pytest.fixture
def simulator(monkeypatch):
    # The fake operation depends on both arguments and keeps graph pointers live.
    def signal(x, w, dtype=None):
        return x[..., :1] + w[:, None, :, 0]

    def original(grid, x, w, y, t, **kw):
        assert grid == (len(x), 1, N // kw["BN"]) and t == x.shape[1]
        y.copy_(signal(x, w))

    def candidate(grid, x, w, y, **kw):
        assert grid == (4, len(x)) and x.shape == (len(w), kw["T"], K)
        assert kw["num_warps"] == 1 and kw["BK"] in (128, 256)
        y.copy_(signal(x, w))

    monkeypatch.setattr(trial, "dispatch", lambda obj, arm: dict(text_sha256=arm))
    proxy = NS(stack=torch.stack, bfloat16=torch.bfloat16, int16=torch.int16, equal=torch.equal,
               isfinite=torch.isfinite,
               cuda=NS(CUDAGraph=h.Graph, graph=h.capture, Event=h.fake_event, synchronize=lambda: None))
    ops = NS(grouped_linear=signal, _grouped_linear_kernel=h.Kernel(original))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        weights = torch.arange(len(LAYERS), dtype=torch.bfloat16)[:, None, None, None].expand(-1, 4, N, K)
        x = torch.arange(K, dtype=torch.bfloat16).expand(len(LAYERS), 4, 16, K)
        yield proxy, ops, h.Kernel(candidate), weights, x
    finally:
        torch.set_num_threads(threads)


def test_rehearse_matrix(simulator):
    proxy, ops, candidate, w, x = simulator
    for streams in STREAMS:
        for width in WIDTHS:
            for rotate in (False, True):
                row = trial.measure(proxy, ops, candidate, w[:, :streams], x[:, :streams], width, rotate)
                assert row["calls"] == 12 and row["words_per_check"] == 12 * streams * width * N
                assert set(row["ratios"]) == ({"control"} if width == 1 else {"control", "tuned"})
                assert all(len(v) == 20 for v in row["samples_us"].values())
                assert set(row["launches"]) == set(row["ratios"]) | set(SHORTLIST)


def test_reject_stale_graph_and_overrun(simulator):
    proxy, ops, kernel, w, x = simulator
    for fault in ("stale", "overrun"):
        def corrupt(grid, a, b, out, **kw):
            kernel.fn(grid, a, b, out, **kw)
            if fault == "stale":
                out.copy_(ops.grouped_linear(x[0, :1, :1], b))
            else:
                out.as_strided((1,), (1,), out.storage_offset() - 1).zero_()

        with pytest.raises(ValueError, match="mismatch or guard"):
            trial.measure(proxy, ops, h.Kernel(corrupt), w[:, :1], x[:, :1], 1, True)
