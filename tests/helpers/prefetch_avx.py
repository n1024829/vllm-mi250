





import statistics


def choose(policy, name, ids, nv):
    """A policy contains the minimum mean assignments per distinct expert."""
    threshold = policy.get(("nv/" if nv else "mx/") + name)
    if threshold is None or len(ids) < (64 if nv else 16):
        return False
    return len(ids) >= threshold * len(set(ids.tolist()))


def fit(rows):
    """Keep only a consistent winning suffix of the controlled reuse sweep."""
    limit = None
    for row in sorted(rows, key=lambda r: -r["multiplicity"]):
        ratios = row["ratios"]["reuse"]
        if statistics.median(ratios) < 1.04 or sum(v > 1 for v in ratios) < .75 * len(ratios):
            break
        limit = row["multiplicity"]
    return limit
