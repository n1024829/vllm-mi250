"""Build or verify the offline load experiment. Keep all model inputs separate."""
import argparse
from itertools import chain
import os
from pathlib import Path
import subprocess
import sys

from cdna2 import dspark
from cdna2.io import canonical, digest, read, save, sha
from cdna2.models import ROOT
from cdna2.runtime import runtime
from scripts import mini_load as load, mini_load_sites as sites, mini_study_package as package
from scripts.dspark_pair import require
from scripts.mini_study import INPUTS, RESERVE
from scripts.mini_load_device import LIMIT

EXTRA = ["mini_load.py", "mini_load_device.py", "mini_load_sites.py", "mini_load_dry.py",
         "mini_load_package.py", "mini_load_report.py", "mini_load_kernels.py", "prefetch_variants.py"]
ARCHIVE = "mini-load.zip"


def plan(builds):
    identities = sites.prepare(builds)
    return dict(servers={arm: sites.settings(Path("packed"), identities, arm) for arm in sites.ARMS},
                runtime=runtime(), draft=dspark.draft_lock(), inputs=INPUTS, execution_authorized=False,
                reserve_s=RESERVE, limit_s=LIMIT, loads=list(load.LOADS), prefill_lengths=list(load.LENGTHS),
                seeds=list(load.SEEDS), profile_separate=True)


def verify(manifest):
    require(Path.cwd().resolve() == ROOT, "Run from the extracted root")
    package.verify_files(ROOT, manifest)
    actual = read(ROOT/"plan.json")
    expected = plan(ROOT/"packed")
    require(canonical(actual) == canonical(dict(expected, offline=actual["offline"])), "Changed load plan")
    return actual


def freeze(work, inputs, out):
    require(digest(read(inputs)) == INPUTS, "Different private inputs")
    record = plan(work/"sites")
    evidence = {}
    for name in ("compile", "replay"):
        summary = work/"full"/name/"summary.json"
        info = read(summary)
        require(info["device_execution"] is False and info["compiler"] == "3.9.0"
                and info["source"] == sha(ROOT/"scripts/mini_load_kernels.py")
                and info["builds"] == {k: v["site_sha256"] for k, v in record["servers"].items()},
                "Unmatched kernel evidence")
        evidence[name] = sha(summary)
        if name == "compile":
            require(len(info["objects"]) == 12 and all(
                obj["sha256"] == sha(summary.parent/(key+".hsaco")) and not obj["stats"]["scratch"]
                and obj["stats"]["mfma"] for key, obj in info["objects"].items()), "Changed GPU object")
        else:
            expected = {(rows, proj, nv) for rows in (5, 10, 15, 20, 24, 32, 256, 512)
                        for proj in ("w13", "w2") for nv in ([True, False] if rows >= 256 else [True])}
            require(len(info["replay"]) == len(expected) and expected == {
                (r["rows"], r["projection"], r["nv"]) for r in info["replay"]
                if r["exact_words"] == r["rows"]*8*r["columns"]
                and r["columns"] == (64 if r["rows"] in (24, 32) else 32)
                and r["k"] == (2304 if r["projection"] == "w13" else 1152)}, "Missing interpreter cases")
    depth = read(work/"depth.json")
    study = load.replay_depth(depth)
    require(study["offsets"] == 874 and depth["site"] == record["servers"]["direct4"]["site_sha256"]
            and depth["draft"] == record["draft"], "Mismatched CPU depth replay")
    record["offline"] = dict(evidence, depth=sha(work/"depth.json"))
    payload = package.payload(work/"sites", None, record, extra_scripts=EXTRA, extra_sites=sites.ARMS[1:])
    guide = ("MINI-LOAD.md", (ROOT/"MINI-LOAD.md").read_bytes())
    result = package.write_archive(out, record, chain(payload, [guide]), filename=ARCHIVE)
    save(out/"depth-work.json", study)
    return result


def rehearse(release, inputs, out, checksum):
    checkout, manifest = package.extract_archive(release, out, checksum, filename=ARCHIVE)
    subprocess.run([sys.executable, "-B", "-m", "scripts.mini_load_dry", manifest, str(inputs.resolve()),
                    str((out/"evidence").resolve())], env=dict(os.environ, PYTHONPATH=str(checkout.resolve()),
                    PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1"), cwd=checkout, check=True)
    package.verify_files(checkout, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "rehearse"))
    parser.add_argument("source", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.mode == "freeze":
        print(canonical(freeze(args.source, args.inputs, args.output)))
    else:
        rehearse(args.source, args.inputs, args.output, args.sha256)
