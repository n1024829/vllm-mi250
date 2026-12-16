"""Anonymous verifier routes for the optional device sensitivity component."""
from pathlib import Path
from random import Random

from cdna2.io import read
from cdna2.verifier import SEED, histogram
from scripts.dspark_pair import require

FIXTURES = Path(__file__).with_name("mini-sensitivity.json")
COUNT = 16


def fixtures(width, counts, visits, seed=SEED):
    """Apportion expert multiplicities, then realise the bipartite degree sequence."""
    require(width in (8, 16) and len(counts) == 16 and type(visits) is int and visits > 0
            and all(type(c) is int and c >= 0 for c in counts) and not any(counts[width:])
            and sum(i*c for i, c in enumerate(counts, 1)) == 8*width*visits, "Invalid histogram")
    # Preserve the nearest possible mean active count. Use the two most
    # populated bins to absorb rounding, conserving exactly eight slots per row.
    bins = [[] for _ in range(COUNT)]
    loads = [0]*COUNT
    high = [i for i in range(width, 2, -1) for _ in range(round(counts[i-1]*COUNT/visits))]
    active = round(sum(counts)*COUNT/visits) - len(high)
    pairs = width*8*COUNT - sum(high) - active
    require(0 <= pairs <= active, "Cannot balance low bins")
    for size in high + [2]*pairs + [1]*(active-pairs):
        index = min(range(COUNT), key=loads.__getitem__)
        bins[index].append(size)
        loads[index] += size
    rng = Random(seed)
    for degrees in bins:
        rows = [[] for _ in range(width)]
        for e, size in zip(rng.sample(range(128), len(degrees)), degrees, strict=True):
            for row in sorted(rows, key=len)[:size]:
                row.append(e)
        for row in rows:
            rng.shuffle(row)
        histogram(rows)
        yield rows


def representative(width, fmt):
    for key, data in read(FIXTURES)["observed"].items():
        if key.endswith(f"/{width}/{fmt}"):
            for i, ids in enumerate(fixtures(width, **data)):
                yield f"sensitivity/{key}/{i}", ids
