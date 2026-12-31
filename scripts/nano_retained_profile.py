"""Measure exposed device time in one verified Nano replay without adding overlapping shares."""

import math
from collections import Counter, defaultdict


def exposed(summary, intervals, groups):
    """Bound removable busy microseconds for fixed intervals, with uncertain attribution.

    Each interval is (start_us, end_us, component) after sequence alignment.
    Treat unmapped intervals as unrelated in the lower bound and as entirely
    removable in the upper bound. Known work still running masks both bounds.
    Neither bound predicts how reducing a kernel changes launch times.
    """
    if summary["mode"] != "decode" or summary["sequence_aligned"] is not True:
        raise ValueError("Expected an aligned decode replay")
    components = summary["components"]
    known = set(components) - {"other", "unattributed"}
    if not groups or any(
        not isinstance(selection, (set, frozenset)) or not selection or not selection <= known
        for selection in groups.values()
    ):
        raise ValueError("Expected nonempty groups of known Nano components")
    events = defaultdict(Counter)
    launches = Counter()
    for start, end, component in intervals:
        if (
            component not in components
            or not all(type(v) in (float, int) and math.isfinite(v) for v in (start, end))
            or not 0 <= start < end
        ):
            raise ValueError("Invalid device interval")
        events[start][component] += 1
        events[end][component] -= 1
        launches[component] += 1
    if not events or launches.total() != summary["kernel_count"]:
        raise ValueError("Incomplete device trace")

    # Count distinct active labels, including nested work and equal endpoints.
    running = Counter()
    spans = defaultdict(float)
    previous = 0
    for timestamp, changes in sorted(events.items()):
        if running:
            spans[frozenset(running)] += timestamp - previous
        running.update(changes)
        running = +running
        previous = timestamp

    def check(value, expected):
        if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("Busy time disagrees with Nano profile")

    check(math.fsum(spans.values()), summary["busy_us"])
    for name, row in components.items():
        if launches[name] != row["launches"]:
            raise ValueError("Component launch count disagrees with Nano profile")
        check(math.fsum(t for labels, t in spans.items() if name in labels), row["busy_us"])

    results = {}
    for name, group in groups.items():
        selected = frozenset(group)
        results[name] = {
            "lower_us": math.fsum(t for labels, t in spans.items() if labels <= selected),
            "upper_us": math.fsum(t for labels, t in spans.items() if (labels & known) <= selected),
        }
    return results
