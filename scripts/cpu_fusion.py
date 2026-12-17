"""Offline Mini fusion A component audit and synthetic paired-decode decision."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median, quantiles
from unittest.mock import patch
import zipfile

from cdna2 import fusion
from cdna2.io import save, sha
from cdna2.models import ROOT
from scripts import fusion_bench as gate
from scripts.fusion_bench import require
from scripts.mi210.expert_steps import COUNTS


def sensitivity(base=35.54, other=37.61):
    """Budget on each decode interval. Never sum isolated kernel timings."""
    return {name: dict(target_tps=target, baseline_ms=1000/base, target_ms=1000/target,
                       saving_ms=1000/base - 1000/target)
            for name, target in (("five_percent", base*1.05), ("historical_measured", other))}


def paired(row):
    """Compare by event round. expert_steps alternates control-first and A-first."""
    samples = row["samples_ms"]
    require(set(samples) == set(row["median_ms"]) == {"control", "variant"}, "Unexpected comparator")
    for arm, times in samples.items():
        require(len(times) == 20 and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in times)
                and median(times) == row["median_ms"][arm], "Incomplete, invalid or changed sample timings")
    rounds = list(zip(samples["control"], samples["variant"], strict=True))
    delta = [1000*(a-b) for a, b in rounds]
    first, second = delta[1::2], delta[::2]
    q1, _, q3 = quantiles(delta, n=4, method="inclusive")
    return dict(
        format=row["format"], tokens=row["tokens"], pairs=len(delta),
        comparator_us=1000*median(samples["control"]), A_us=1000*median(samples["variant"]),
        paired_ratio=median(a/b for a, b in rounds), saving_us=median(delta), quartiles_us=[q1, q3],
        wins=sum(d > 0 for d in delta), ties=delta.count(0),
        A_first_wins=sum(d > 0 for d in first), A_second_wins=sum(d > 0 for d in second),
        balanced_saving_us=median((a+b)/2 for a, b in zip(first, second, strict=True)),
    )


def components(path, *, direct):
    """Read just the redacted archive. Bind the older unflagged arm to its named job."""
    job = "direct" if direct else "step-A"
    outer = sha(path)
    require(path.name == job + ".zip" and path.with_suffix(".zip.sha256").read_text().split()
            == [outer, path.name], "Wrong component archive or checksum")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and sum(f.file_size for f in z.infolist()) <= 160*2**20,
                "Invalid zip inventory")
        manifest = json.loads(z.read("SHA256SUMS.json"))
        require(set(names) == set(manifest) | {"SHA256SUMS.json"}
                and all(sha256(z.read(name)).hexdigest() == value for name, value in manifest.items()),
                "Component export member changed")
        index = json.loads(z.read("index.json"))
        name, = [n for n in names if re.fullmatch(r"server-\d+/components\.jsonl", n)]
        receipt = name.replace("components.jsonl", "receipt.json")
        status = json.loads(z.read("status.json"))[job]
        detail = status["detail"]
        require(not index["malformed_or_large"] and status["state"] == "pass" and status["code"] == 0
                and detail["count"] == 8 and detail["diagnostic"] is True
                and all(re.fullmatch("[a-f0-9]{64}", index["raw"][p]) for p in (name, receipt)),
                "Missing or failed component job")
        if not direct:
            require(detail["calls_sha256"] == index["raw"][receipt], "Changed baseline receipt")
        data = json.loads(z.read(receipt))
        records = [json.loads(line) for line in z.read(name).splitlines()]
    require(re.fullmatch("[a-f0-9]{64}", data["build_sha256"]), "Missing component build")
    for r in [data, *records]:
        require(r["arm"] == "A" and r["diagnostic"] is True and not r.get("synthetic")
                and r.get("vs_activation", False) is direct, "Wrong or ambiguous component comparator")
    shapes = [(layer, fmt, t) for layer, fmt in ((0, "nvfp4"), (20, "mxfp8")) for t in COUNTS]
    for r, (layer, fmt, t) in zip(records, shapes, strict=True):
        require((r["layer"], r["format"], r["tokens"], r["seed"]) == (layer, fmt, t, 7794+t)
                and r["replay"] is True and r["exact"] is True
                and r["graph_repeats"] == (16 if t <= 8 else 4), "Wrong fixture, repeats or replay")
    return dict(comparator="activation" if direct else "control", archive_sha256=outer,
                explicit_comparator=all("vs_activation" in r for r in [data, *records]),
                build_sha256=data["build_sha256"], vllm=data["vllm"], rows=[paired(r) for r in records])


def history(root):
    control = components(root / "follow/exports/step-A.zip", direct=False)
    activation = components(root / "last/exports/direct.zip", direct=True)
    require(all(control[k] == activation[k] for k in ("build_sha256", "vllm")),
            "Component builds or runtime fingerprints differ")
    return dict(control=control, activation=activation)


def inventory():
    """Report file-set differences, without changing or granting either gate."""
    base = runpy.run_path(str(ROOT / "scripts/parity-handoff.py"))["MINI_TESTS"]
    return dict(missing_from_fusion={tier: sorted(set(base[tier])-set(files))
                                     for tier, files in gate.TIER_FILES.items()},
                reviewed_model_cases=len(gate.model_cases()))


def rehearse(folder, builds=None):
    if builds is None:
        identities = ["1"*64, "2"*64]
    else:
        control = builds / "control/site"
        identities = [fusion.verify(builds / name / "site", name, control) for name in ("control", "A")]
    # fusion_dry is also a standalone script and imports its sibling by short name.
    with patch.dict("sys.modules", fusion_bench=gate):
        from scripts.fusion_dry import rehearse as dry
        result = dry(folder, "A", identities)
    require(result["synthetic"] and not result["device_execution"] and not result["qualified"]
            and result["simulated_result"]["qualified"] is False, "Dry result cannot qualify")
    return dict(synthetic=True, qualified=False, verified_sites=builds is not None,
                rejected=len(result["rejected"]), statistics=result["simulated_result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, help="Prior run containing redacted follow/last exports")
    parser.add_argument("--builds", type=Path, help="Fresh verified control and A (otherwise synthetic IDs)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(device_execution=False, qualified=False, sensitivity=sensitivity(), inventory=inventory(),
                  rehearsal=rehearse(args.output / "dry", args.builds),
                  historical_components=history(args.history) if args.history else None)
    save(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
