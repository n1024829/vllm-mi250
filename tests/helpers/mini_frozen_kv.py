from copy import deepcopy

from tests.helpers.dspark_pair import require


def pages(length, edge, page=64):
    """Keep both edges in BF16 and leave incomplete pages alone."""
    if min(length, edge) < 0 or page <= 0 or edge % page:
        raise ValueError("Invalid cache range")
    start = min(length, edge)
    return start, max(start, (length - edge) // page * page)


def branch(source, visits, bounds, arm, restore):
    """The independent cache copy simulates view selection, not device storage cost."""
    cache = deepcopy(source)
    start, stop = bounds
    require(arm in ("bf16", "v8", "kv8", "late4"), "Unknown policy")
    if start == stop or arm == "bf16":
        return cache
    for idx in visits[-4:] if arm == "late4" else visits:
        layer = cache.layers[idx]
        for bank in [layer.values] if arm == "v8" else [layer.keys, layer.values]:
            region = bank[:, :, start:stop, :]
            require(region.shape == (1, 8, stop - start, 128), "Missing full-attention rows")
            region.copy_(restore(region, "int8"))
    return cache
