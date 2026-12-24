"""Compare single-resident Nano decode graph policies on offline traces."""

import argparse
import json
from itertools import combinations
from pathlib import Path

BASELINE = (128, 2048, 4096)
OPTIONAL = (128, 256, 512, 1024)


def replay(trace, widths=BASELINE, *, hold=False):
    """Each event is (active decode rows, scheduler max_seq_len).

    (0, 0) models ineligible eager work preserving residency. Supply a
    separate trace per engine lifetime, bank, stream and cache allocation.
    """
    if (
        type(hold) is not bool
        or type(widths) is not tuple
        or any(type(w) is not int for w in widths)
        or widths[-2:] != (2048, 4096)
        or tuple(sorted(set(widths))) != widths
        or not set(widths[:-2]) <= set(OPTIONAL)
    ):
        raise ValueError("Invalid graph widths")
    rows = width = 0
    body_run = head_run = 0
    stats = dict(
        warmups=0,
        body_captures=0,
        head_captures=0,
        evictions=0,
        replays=0,
        key_positions=0,
        expanded_steps=0,
        peak_expanded_kv_bytes=0,
    )
    for active, length in trace:
        if type(active) is not int or type(length) is not int:
            raise ValueError("Expected integer decode metadata")
        if active == length == 0:
            continue
        if not 1 <= active <= 4 or not 2 <= length <= 4096:
            raise ValueError("Expected eligible 4K decode or (0, 0)")
        bucket = next(n for n in widths if length <= n)
        # Never force index selection on a short batch to save a capture.
        if hold and active == rows and bucket < width <= 2048:
            bucket = width
        if (rows, width) != (active, bucket):
            stats["evictions"] += bool(rows)
            body_run = 0
            if rows != active:
                head_run = 0
            rows, width = active, bucket
        stats["warmups"] += body_run == 0
        stats["body_captures"] += body_run == 1
        stats["head_captures"] += head_run == 1
        stats["replays"] += body_run >= 1
        head_run += 1
        body_run += 1
        positions = rows * min(width, 2048)
        # A lower aggregate can hide a regression on short histories, even
        # when the trace's peak is smaller. Compare each step to its control.
        control = next(n for n in BASELINE if length <= n)
        stats["expanded_steps"] += min(width, 2048) > min(control, 2048)
        stats["key_positions"] += positions
        stats["peak_expanded_kv_bytes"] = max(stats["peak_expanded_kv_bytes"], positions * 512 * 4)
    if not rows:
        raise ValueError("No eligible decode")
    return dict(widths=widths, hold=hold, **stats)


def shortlist(trace):
    """Minimize padded work without increasing baseline graph churn."""
    trace = tuple(trace)
    control = replay(trace)
    best = control
    for count in range(len(OPTIONAL) + 1):
        for extra in combinations(OPTIONAL, count):
            for hold in (False, True):
                candidate = replay(trace, extra + (2048, 4096), hold=hold)
                if candidate["expanded_steps"] or any(
                    candidate[k] > control[k]
                    for k in ("warmups", "body_captures", "evictions", "peak_expanded_kv_bytes")
                ):
                    continue
                keys = ("key_positions", "warmups", "body_captures")
                if tuple(candidate[k] for k in keys) < tuple(best[k] for k in keys):
                    best = candidate
    return dict(control=control, candidate=best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace", type=Path, nargs="?", help="JSON pairs of decode row count and maximum length"
    )
    args = parser.parse_args()
    trace = (
        json.loads(args.trace.read_bytes())
        if args.trace
        else [(rows, end) for rows in (1, 4, 3, 2) for end in range(129, 193)]
    )
    print(json.dumps(shortlist(trace), indent=2))
