"""Bound linear-only shortlist review. No launch, staging or serving switches."""
import argparse
from pathlib import Path

from cdna2.io import digest, read, rows, save, sha
from cdna2.runtime import runtime
from scripts.dspark_pair import require
from scripts.mini_extensions import projections
from scripts.mini_sensitivity import FIXTURES, projection_review
from scripts.verifier_select import validate


def review(root, identity):
    import re
    require(re.fullmatch("[0-9a-f]{64}", identity), "Expected the current control site digest")
    prior = validate(read(FIXTURES)["shortlist"])["linear"]
    table = dict(expert={}, linear={})
    reports, sources = {}, {}
    for width in (8, 16):
        dest = root/f"rotate-{width}"
        cfg = read(dest/"config.json")
        device, = cfg["devices"]
        require("MI210" in device["name"] and "synthetic" not in device["name"]
                and device["arch"] == "gfx90a" and device["supported"] is True
                and cfg["vllm"].split("+")[0] == runtime()["vllm"], "Wrong device or runtime")
        projections(dest, width, identity)
        sources[str(width)] = sha(dest/"complete.json")
        report = projection_review(rows(dest/"components.jsonl"), width, cfg["budget"])
        reports.update(report)
        table["linear"].update({k:prior[k] for k,v in report.items() if v["eligible"]})
    return dict(build=identity, inputs=sources, source="device", linear=reports,
                table=validate(table), table_sha256=digest(table), execution_authorized=False,
                qualified=False, comparisons=[dict(clients=c, repeats=3, pairs=72,
                    order=["control", "linear", "linear", "control"])
                    for c in (1,2) if any(int(k.split("/")[0]) <= c*8 for k in table["linear"])])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("site_sha256")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    require(not args.output.exists(), "Use a fresh output")
    save(args.output, review(args.root, args.site_sha256))
