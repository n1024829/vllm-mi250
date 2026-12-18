"""Offline checks of unmodified vLLM packing and free block handling."""
import random
from types import SimpleNamespace as NS

import pytest

from scripts import mini_v8_shared_cpu as shared


@pytest.fixture(scope="module")
def api():
    if not (shared.ROOT / "vllm/v1/core/kv_cache_planning.py").exists():
        pytest.skip("Needs the local pinned source tree")
    # Only the byte-level rehearsal in the standalone CLI needs CPU PyTorch.
    return shared.load(shared.ROOT, NS(int8="int8", bfloat16="bf16"))[1]


@pytest.mark.parametrize("order", ["BLHNC", "BLNHC"])
@pytest.mark.parametrize("draft", [False, True])
def test_no_custom_grouping(api, order, draft):
    p = shared.plan(api, order, draft)
    assert len(p.groups) == (14 if draft else 16)
    assert len(p.owners) == (99 if draft else 96)
    assert p.stride == (904 if draft else 776) * 1024
    assert all(t.block_stride == p.stride for t in p.cache.kv_cache_tensors)
    assert max(g.page_size_bytes for g in p.groups) == p.stride
    # Do not silently apply the layer-major layout to these overlaid groups.
    with pytest.raises(ValueError, match="mixed page sizes"):
        api.validate_kv_cache_layout(api.KVCacheLayout.LBNHC, p.groups)


def test_budget_tradeoff(api):
    p = shared.plan(api, "BLNHC")
    data = shared.pressure(api, p)
    assert data["fixed_budget"] == 10608386048
    assert data["shared_budget"] == 10692460544
    assert data["shared_at_fixed_budget"]["admitted"][:3] == [False, False, True]
    assert data["shared_at_own_budget"]["admitted"] == [True]*6
    assert data["overflow"]["admitted"] == [True, False, True]
    assert data["shared_at_own_budget"]["to_window"] == 6168
    assert data["shared_at_own_budget"]["to_full"] == 6168


def test_random_transitions(api):
    rng = random.Random(1812)
    requests = [[rng.randrange(9) for _ in range(16)] for _ in range(500)]
    result = shared.replay(api, 64, requests)
    assert result["admitted"] == [sum(row) <= 64 for row in requests]
    assert min(result["to_full"], result["to_window"]) > 0
    swap = shared.replay(api, 16, [[16, 0], [0, 16], [16, 0]])
    assert swap == dict(admitted=[True]*3, to_window=16, to_full=16)


@pytest.mark.parametrize("bad", [[], [[]], [[1, -1]], [[1], [0, 2]]])
def test_invalid_pressure(api, bad):
    with pytest.raises(ValueError):
        shared.replay(api, 12, bad)
