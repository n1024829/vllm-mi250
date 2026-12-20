"""Offline package validation and two-rank smoke. Never select a transport by product."""

import argparse
from pathlib import Path

from vllm_cdna2.io import read, save


def pair(topology, ranks=None):
    dies = topology["dies"]
    if len(dies) != 2 or any(
        not topology.get(k) for k in ("rocm", "rccl", "driver", "fabric", "package_source")
    ):
        raise ValueError("Two dies and observed fabric, package and version evidence required")
    for key in ("rocr", "bdf", "die"):
        if len({d.get(key) for d in dies}) != 2 or any(d.get(key) in ("", None) for d in dies):
            raise ValueError("Duplicate or missing die identity")
    if (
        not dies[0].get("package")
        or dies[0]["package"] != dies[1].get("package")
        or any(
            d.get("product") != "MI250"
            or d.get("arch") != "gfx90a"
            or type(d["rocr"]) is not int
            or d["rocr"] < 0
            or d.get("numa", -1) < 0
            or d.get("bytes", 0) <= 0
            for d in dies
        )
        or topology["fabric"].lower() in ("unknown", "missing")
    ):
        raise ValueError("Require identified same-package MI250 dies")
    if ranks is not None:
        if (
            len(ranks) != 2
            or sorted(r["rank"] for r in ranks) != [0, 1]
            or any(
                r.get("verdict") != "pass"
                or r.get("rocr") != dies[r["rank"]]["rocr"]
                or not r.get("transport")
                or r.get("error")
                for r in ranks
            )
            or len({r["transport"] for r in ranks}) != 1
        ):
            raise ValueError("Missing, failed or mismatched collective")
    return {
        "device_family": "MI250",
        "rocr": [d["rocr"] for d in dies],
        "fabric": topology["fabric"],
        "collective_checked": ranks is not None,
        "qualified": False,
        "custom_collective": False,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dry-run", type=Path)
    cli.add_argument("--ranks", type=Path)
    cli.add_argument("--smoke", type=Path)
    args = cli.parse_args()
    if args.dry_run and not args.smoke:
        print(pair(read(args.dry_run), read(args.ranks) if args.ranks else None))
    elif args.smoke and not args.dry_run and not args.ranks:
        from vllm_cdna2.models.inkling2_mini.components import collective, gpu

        torch, devices = gpu()
        if len(devices) != 2:
            cli.error("Expose exactly two dies")
        args.smoke.mkdir(parents=True, exist_ok=False)
        save(args.smoke / "devices.json", devices)
        save(args.smoke / "result.json", collective(torch, args.smoke))
    else:
        cli.error("Use --dry-run inventory.json [--ranks ranks.json] or --smoke NEW_DIRECTORY")


if __name__ == "__main__":
    main()
