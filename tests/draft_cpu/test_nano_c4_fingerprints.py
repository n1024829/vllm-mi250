"""Exercise live C4 accounting and fingerprints on CPU buffers without a device runtime."""

from types import SimpleNamespace as NS

import pytest
import torch

from scripts.nano_c4_campaign import accounting, fingerprint


def cache(rows):
    # Eight sparse and 32 recurrent layers. Metadata is shared within a group.
    idx = torch.tensor(rows)
    slots = idx * 2 + 1
    pools = {}
    groups = {}
    for layer in range(40):
        sparse = layer % 5 == 0
        groups[layer] = int(not sparse)
        if sparse:
            raw = torch.arange(12, dtype=torch.uint8).view(6, 2)
            pools[layer] = NS(
                p=2, keys=raw.unsqueeze(-1), scales=raw.float(), kv=(raw + layer).unsqueeze(-1), cache=raw
            )
        else:
            pools[layer] = (
                torch.arange(6, dtype=torch.bfloat16)[:, None],
                torch.arange(6, dtype=torch.float32)[:, None],
            )
    return NS(inputs=NS(rows=len(rows), pools=pools, groups=groups, inputs={0: NS(slots=slots), 1: idx}))


def test_permuted_live_cache_isolation():
    expected = sorted(fingerprint(cache([i]))[0] for i in (1, 2, 3, 4))
    assert len(set(expected)) == 4
    for rows in ((1, 2, 3, 4), (3, 2, 4, 1), (4, 3, 2, 1)):
        graph = cache(rows)
        assert fingerprint(graph) == expected
        graph.inputs.pools[35].kv[5, 1] += 1
        graph.inputs.pools[39][0][0] += 1
        assert fingerprint(graph) == expected


@pytest.mark.parametrize("field", ["keys", "kv", "scales", "convolution", "state"])
def test_peer_damage_changes_only_one_live_digest(field):
    graph = cache([1, 2, 3, 4])
    expected = set(fingerprint(graph))
    if field in ("convolution", "state"):
        graph.inputs.pools[39][int(field == "state")][3] += 1
    else:
        getattr(graph.inputs.pools[35], field)[3, 1] += 1
    assert len(expected.intersection(fingerprint(graph))) == 3


@pytest.mark.parametrize("group", [0, 1])
def test_detects_reused_slots(group):
    graph = cache([1, 2, 3, 4])
    meta = graph.inputs.inputs[group]
    indices = meta.slots if group == 0 else meta
    indices[2] = indices[0]
    with pytest.raises(ValueError, match="Aliased write"):
        fingerprint(graph)


def test_accounting_counts_mixed_pools_once_per_layer():
    pools = cache([1, 2, 3, 4]).inputs.pools
    target = NS(cache_layers={i: NS(pool=lambda p=v: p) for i, v in pools.items()})
    cuda = NS(
        synchronize=lambda: None,
        mem_get_info=lambda: (300, 8000),
        max_memory_allocated=lambda: 6000,
        max_memory_reserved=lambda: 7000,
        memory_allocated=lambda: 5500,
        memory_reserved=lambda: 6500,
    )
    report = accounting(target, NS(cuda=cuda))
    assert report["cache_bytes"] == 8 * 12 + 32 * 6 * (2 + 4)
    assert report["cache_storage_bytes"] == report["cache_bytes"]
    assert report["cache_allocations"] == 72
    assert report["transient_high_water"] == 500 and report["allocator_slack"] == 1000
    cuda.mem_get_info = lambda: (0, 8000)
    with pytest.raises(ValueError, match="Invalid memory"):
        accounting(target, NS(cuda=cuda))


def test_accounting_overlaid_hybrid_groups_and_padded_storage():
    # Two 2048-byte blocks and an allocation tail. Each of the four
    # recurrent groups overlays the eight sparse layers' block layout.
    backing = torch.zeros(4352, dtype=torch.uint8)
    layers = backing[:4096].view(2, 8, 256).unbind(1)
    pools = [NS(cache=layer) for layer in layers]
    for _ in range(4):
        for layer in layers:
            pools.append((layer[:, :64].view(torch.bfloat16), layer[:, 64:].view(torch.float32)))
    target = NS(cache_layers={i: NS(pool=lambda p=v: p) for i, v in enumerate(pools)})
    cuda = NS(
        synchronize=lambda: None,
        mem_get_info=lambda: (300, 8000),
        max_memory_allocated=lambda: 6000,
        max_memory_reserved=lambda: 7000,
        memory_allocated=lambda: 5500,
        memory_reserved=lambda: 6500,
    )
    report = accounting(target, NS(cuda=cuda))
    assert report["cache_bytes"] == 5 * 4096 > report["peak_bytes"]
    assert report["cache_storage_bytes"] == 4352
    assert report["cache_allocations"] == 1
    for field, wrong in (
        ("memory_allocated", 4351),
        ("memory_allocated", 6001),
        ("memory_reserved", 5400),
        ("max_memory_reserved", 6400),
    ):
        broken = NS(**vars(cuda))
        setattr(broken, field, lambda: wrong)
        with pytest.raises(ValueError, match="Invalid memory"):
            accounting(target, NS(cuda=broken))
    del target.cache_layers[39]
    with pytest.raises(ValueError, match="Incomplete Nano"):
        accounting(target, NS(cuda=cuda))
