"""Reduce the sealed C1/C4 receipts and bound logical attention work separately."""
import argparse
from math import ceil
from pathlib import Path
from statistics import median

from cdna2.io import save
from scripts.dspark_pair import require
from scripts.mi210 import review_compact as review
from scripts.mini_headroom import WINDOW
from scripts.mini_kv_probe import geometry


def model(n, pages=ceil(WINDOW/32)):
    """Payload at a specified table capacity. Ignores alignment, transfer reuse and hardware rates."""
    require(n in (1, 4) and pages >= ceil(WINDOW/32), "Unexpected capacity")
    tiles = ceil(pages*32/64)
    kv = geometry(262144)
    per_group = 4*tiles*8*n*3*129
    heads_per_launch = ceil(8 / ceil(8 / ((1 << 30)//per_group)))
    launches = ceil(8/heads_per_launch)
    visits = len(kv["visits"])
    return dict(table_pages=pages, tiles=tiles, visits=visits, kv_heads_per_launch=heads_per_launch,
                full_reader_launches=visits*launches, max_partial_bytes=heads_per_launch*per_group,
                all_partial_bytes=8*per_group, prefix_kv_read_bytes=kv["bf16_bytes"]*n,
                unique_prefix_bytes=kv["bf16_bytes"], zero_bytes_avoidable=visits*4*tiles*8*n*24*128)


def measure(root):
    review.verify(root)
    v = review.checked(root/"ready/long-headroom.checked.json")["long-headroom"]
    review.shared(v)
    results = dict()
    for n in (1, 4):
        groups = [b for b in v["branches"] if b["clients"] == n]
        records = [r for b in groups for r in b["requests"]]
        report = dict(decode=median(r["decode_tps"] for r in records), ttft=median(r["ttft"] for r in records),
                      elapsed=median(r["elapsed"] for r in records), aggregate=median(b["aggregate"] for b in groups),
                      range_decode=[min(r["decode_tps"] for r in records), max(r["decode_tps"] for r in records)],
                      seeds=[dict(seed=b["seed"], median=median(r["decode_tps"] for r in b["requests"]),
                                  aggregate=b["aggregate"]) for b in groups])
        results[f"long/{n}"] = report
        for kind, size in (("fixed", 16), ("application", 12)):
            batches = [b for i in (0, 1) for b in review.checked(
                root/f"r1/bf16-{i}.checked.json")["curve"][kind][str(n)]]
            require(len(batches) == 4 and all(b["identical"] == b["requests"] == size for b in batches),
                    "Incomplete short control")
            results[f"{kind}/{n}"] = dict(
                decode=median(b["decode_tps"]["median"] for b in batches),
                ttft=median(b["ttft_s"]["median"] for b in batches),
                elapsed=median(b["elapsed_s"]["median"] for b in batches),
                aggregate=median(b["aggregate_tps"] for b in batches),
                refill=median(b["refill_tps"] for b in batches),
                joint=median(b["full_decode_fraction"] for b in batches),
                inflight=median(b["full_inflight_fraction"] for b in batches))
    required = 1-results["long/4"]["decode"]/25
    return dict(measured=results, modeled={str(n): model(n) for n in (1, 4)},
                hypothetical_25_tps=dict(time_reduction=required, share_if_doubled=2*required,
                                         share_if_quadrupled=required/.75))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    save(args.out, measure(args.root))
