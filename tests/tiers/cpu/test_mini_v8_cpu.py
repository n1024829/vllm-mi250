"""Standalone CPU layout tests. No upstream tree, model or hardware needed."""
import math
import random
import struct

import pytest

from scripts.mini_v8_cpu import BF16, PAGE, Demand, History, Pool, encode, exercise, offsets, prefill, reserve


def bf16(values):
    # All source numbers below are exactly representable in BF16.
    result = bytearray()
    for x in values:
        b = struct.pack("<f", x)
        assert b[:2] == b"\0\0"
        result.extend(b[2:])
    return bytes(result)


@pytest.mark.parametrize("order", ["LBHNC", "LBNHC"])
def test_every_row(order):
    pool = Pool(2, PAGE)
    h = History(pool, order)
    h.append(33)
    assert PAGE == 97 * 1024 and pool.stride == 776 * 1024
    sentinel = pool.buffer(h.ids[1])
    sentinel[:] = b"\x55" * len(sentinel)
    expected = {}
    for visit in range(8):
        for token in range(32):
            for head in range(8):
                row = head * 32 + token if order == "LBHNC" else token * 8 + head
                start = visit * PAGE
                assert offsets(order, visit, token, head) == (
                    start + row * 256, start + 65536 + row * 128, start + 98304 + row * 4)
                # Test key bytes including signed zero. Scales and payloads vary by row.
                key = bf16([visit, token, head, -0.0] * 32)
                step = 2.0 ** (visit - head)
                values = [step * x for x in (127, -127, .5, -.5, token, -token, 0, head)] * 16
                pos = token, visit, head
                h.write(*pos, key, bf16(values))
                expected[pos] = key, (127, -127, 1, -1, token, -token, 0, head) * 16, step
    for pos, result in expected.items():
        assert h.read(*pos) == result
    assert sentinel == b"\x55" * len(sentinel)


def test_quantisation():
    zeros, scale = encode(bytes(256))
    assert zeros == bytes(128) and scale == pytest.approx(1e-6, rel=1e-7)
    rng = random.Random(124)
    for _ in range(50):
        values = [rng.randint(-250, 250) * 2.0 ** rng.randint(-10, 4) for _ in range(128)]
        packed, scale = encode(bf16(values))
        assert scale == pytest.approx(max(map(abs, values)) / 127, rel=1e-7)
        for x, q in zip(values, struct.unpack("<128b", packed)):
            assert -127 <= q <= 127
            assert abs(x - q * scale) <= .50002 * scale
    with pytest.raises(ValueError):
        encode(bf16([math.inf] * 128))
    with pytest.raises(ValueError):
        encode(bytes(255))


@pytest.mark.parametrize("accepted", range(9))
def test_rejection_at_boundary(accepted):
    pool = Pool(4, PAGE)
    parent = History(pool, "LBHNC")
    parent.append(32)
    key = bf16([1] * 128)
    parent.write(31, 7, 7, key, key)
    original = parent.read(31, 7, 7)
    with pytest.raises(ValueError):
        parent.fork(31)
    child = parent.fork(32)
    with pytest.raises(ValueError):
        child.write(31, 7, 7, bytes(256), key)
    child.append(29)
    child.append(8)
    for pos in range(61, 69):
        child.write(pos, 7, 7, bf16([pos] * 128), key)
    child.truncate(61 + accepted)
    assert len(pool.refs) == (2 if accepted <= 3 else 3)
    child.append(8 - accepted)
    for pos in range(61, 61 + accepted):
        assert child.read(pos, 7, 7)[0] == bf16([pos] * 128)
    for pos in range(61 + accepted, 69):
        with pytest.raises(ValueError, match="Unwritten"):
            child.read(pos, 7, 7)
        child.write(pos, 7, 7, bytes(256), bytes(256))
        assert child.read(pos, 7, 7)[1] == (0,) * 128
    child.truncate(0)
    assert parent.read(31, 7, 7) == original
    parent.truncate(0)
    assert not pool.refs and len(set(pool.free)) == 4


def test_atomic_admission_and_recycling():
    pools = Demand(8, 5).pools()
    full, window = pools
    assert window.stride == 8 * BF16 == 1048576
    before = [p.free.copy() for p in pools]
    for request in (Demand(9, 1), Demand(1, 6)):
        with pytest.raises(MemoryError):
            reserve(pools, request)
        assert before == [p.free for p in pools]
    a, b = reserve(pools, Demand(8, 5))
    assert a[0] == b[0] == 1
    full.buffer(1)[-1] = 113
    window.buffer(1)[-1] = 201
    assert full.buffer(1)[-1] == 113
    for pool, ids in zip(pools, (a, b)):
        with pytest.raises(KeyError):
            pool.buffer(0)
        pool.release(ids[::2])
        assert sorted(pool.take(len(ids[::2]))) == ids[::2]
        pool.release(ids)
        assert not pool.refs


def test_flight_sensitivity():
    for blocks, expected in [(3889, 10608386048), (7601, 14500700160)]:
        sizes = Demand(8216, blocks).sizes()
        assert sizes["split_v8"] == expected
        assert sizes["bf16"] - sizes["split_v8"] == 2085675008
        assert sizes["padded_v8_64"] > sizes["bf16"]


def test_rolling_prefill_and_branches():
    need = Demand(8216, 3889)
    result = prefill(262912, 4096, need)
    assert result["window_allocations"] == 5 * 8216 + 6 * 32864
    assert 3800 < result["peak_window_blocks"] <= need.window
    assert exercise(262144, need) == dict(full_blocks=8228, extra_blocks=12, extra_bytes=9535488)


def test_repeated_partial_page_reuse():
    rng = random.Random(918)
    cache = History(Pool(5, PAGE), "LBNHC")
    oracle = []
    for step in range(256):
        if len(oracle) > 148 or rng.random() < .2:
            del oracle[rng.randrange(len(oracle)+1):]
            cache.truncate(len(oracle))
        count = rng.randint(1, 8)
        cache.append(count)
        for _ in range(count):
            pos = len(oracle)
            with pytest.raises(ValueError, match="Unwritten"):
                cache.read(pos, 1, 2)
            key = bf16([step, pos] * 64)
            cache.write(pos, 1, 2, key, key)
            oracle.append(key)
        for i, expected in enumerate(oracle):
            assert cache.read(i, 1, 2)[0] == expected
