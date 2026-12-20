import pytest

from vllm_cdna2.models.mistral5 import mistral5 as m5


@pytest.mark.parametrize("name", ["nano", "flash"])
@pytest.mark.parametrize("split", [1, 2, 4, 8])
def test_decode_and_paired_prefill_shapes(name, split):
    model, _ = m5.fixture(name)
    for p in m5.projections(model, split):
        for rows in (1, 2, 4, 5, 16, 255, 256, 512):
            params = m5.schedule(p.n, p.k, "packed", rows, experts=p.experts, repeat=p.repeat)
            assert params.get("BM") == (None if rows <= 4 else 16 if rows < 256 else 32)
            assert params["REPEAT"] == p.repeat and params["E"] == 512
            assert p.n % params["BN"] == p.k % params["BK"] == 0
    for mode in ("bf16", "lookup", "trunc_signed"):
        assert m5.schedule(4, 3072, mode, 1)["BN"] == 4
        assert m5.schedule(32, 3072, mode, 32)["BM"] == 32


@pytest.mark.parametrize("bm", [16, 32])
def test_paired_slots_no_padding_or_expert_leakage(bm):
    ids = [0, 2, 511, -1, 400] * 33 + [0] * 17 + [1]
    slots, owners, end = m5.route_tiles(ids, 401, bm)
    assert end == [len(slots)] == [len(owners) * bm]
    valid = [r for r in slots if r != len(ids)]
    assert sorted(valid) == [r for r, e in enumerate(ids) if 0 <= e < 401]
    assert all(owners[i // bm] == ids[r] for i, r in enumerate(slots) if r != len(ids))
    assert m5.route_tiles([-1, -1], 512, bm) == ([], [], [0])


def test_fail_closed_for_unsupported_schedules():
    for args in [
        (32, 96, "packed", 1),
        (33, 64, "packed", 16),
        (32, 64, "unknown", 4),
        (32, 64, "lookup", 0),
        (4, 64, "packed", 4),
    ]:
        with pytest.raises(ValueError):
            m5.schedule(*args)
    with pytest.raises(ValueError):
        m5.route_tiles([0], 512, 64)
