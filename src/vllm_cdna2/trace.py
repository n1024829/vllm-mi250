"""Diagnostic rocprofv3 CSV summaries. Durations can overlap across queues."""

import csv
import re
from collections import defaultdict


def category(name):
    for kind, pattern in (
        ("collective", "rccl|nccl|all_reduce"),
        ("attention", "attn|attention|sconv"),
        ("quantisation", "quantize|dequant"),
        ("routing/combine", "route|sort|combine|align_block"),
        ("experts", "grouped_mm|grouped_matvec|mini_one|moe|expert"),
        ("projection", "gemm|matvec|linear|k_group"),
    ):
        if re.search(pattern, name, re.I):
            return kind
    return "unattributed"


def summarize(directory):
    totals = defaultdict(int)
    intervals = []
    for path in directory.rglob("*kernel_trace.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
                    name = row["Kernel_Name"]
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError("Review changed rocprofv3 kernel CSV schema") from exc
                if end <= start:
                    raise ValueError("Invalid kernel interval")
                totals[category(name)] += end - start
                intervals.append((start, end))
    if not intervals:
        return {"coverage": "no kernel intervals", "kernel_ns": {}}
    intervals.sort()
    busy = 0
    right = intervals[0][0]
    for start, end in intervals:
        busy += max(0, end - max(right, start))
        right = max(right, end)
    return {
        "coverage": "diagnostic process lifetime including startup and warmup, name-based attribution",
        "kernel_ns": dict(totals),
        "overlap_ns": sum(totals.values()) - busy,
        "uncovered_ns": right - intervals[0][0] - busy,
        "kernel_count": len(intervals),
    }
