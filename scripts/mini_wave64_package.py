"""Create and rehearse an isolated Mini router archive. No device launches."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from cdna2 import dspark
from cdna2.io import canonical, digest, read, sha
from cdna2.models import MINI, ROOT, models
from cdna2.runtime import runtime
from scripts import mini_load as load, mini_load_sites, mini_study_package as package
from scripts import mini_wave64_bench as micro, mini_wave64_sites as sites
from scripts.dspark_pair import require
from scripts.mini_load_device import LIMIT
from scripts.mini_study import INPUTS, RESERVE
from scripts.mini_wave64_device import MICRO_LIMIT

ARCHIVE = "mini-wave64.zip"
EXTRA = """mini_load.py mini_load_device.py mini_load_dry.py mini_load_report.py
mini_load_sites.py prefetch_variants.py mini_wave64_sites.py mini_wave64_kernel.py
mini_wave64_package.py mini_wave64_bench.py mini_wave64_device.py
mini_wave64_report.py mini_wave64_dry.py""".split()
FIXTURE = "5e6daa9aba597d1365775b8b1c91630ec57fbee864900eb8af64c2e067eb3879"


def plan(builds):
    identities = sites.prepare(builds)
    servers = {}
    for arm in sites.ARMS:
        # The launch and projection table always use the ordinary packed BF16 recipe.
        cfg = mini_load_sites.settings(Path("packed"), identities, "bf16")
        cfg.update(site=f"packed/{arm}/site", site_sha256=identities[arm], router=arm,
                   grouped=False, sampling=dict(cfg["sampling"], temperature=0.))
        servers[arm] = cfg
    return dict(servers=servers, execution_authorized=False, runtime=runtime(), inputs=INPUTS,
                target=models()[MINI]["revision"], draft=dspark.draft_lock(), reserve_s=RESERVE,
                micro_s=MICRO_LIMIT, launch_s=LIMIT, jobs=[load.matrix("bf16", i) for i in (0, 1)],
                micro=dict(rows=list(micro.ROWS), scopes=list(micro.SCOPES), repeats=micro.REPEATS,
                           visits=micro.VISITS, rounds=len(micro.ORDERS), kernel=sha(sites.KERNEL)))


def verify(manifest):
    require(Path.cwd().resolve() == ROOT, "Run from the extracted root")
    package.verify_files(ROOT, manifest)
    record = read(ROOT/"plan.json")
    require(canonical(record) == canonical(dict(plan(ROOT/"packed"), offline=record["offline"])),
            "Changed router plan")
    return record


def evidence(work, record):
    proof = {}
    for mode in ("compile", "replay"):
        path = work/mode/"summary.json"
        data = read(path)
        require(data["device_execution"] is False and data["compiler"] == "3.9.0"
                and data["sites"] == {arm: cfg["site_sha256"] for arm, cfg in record["servers"].items()}
                and data["source"] == sha(sites.KERNEL)
                and set(data["results"]) == set(sites.ARMS[1:]), "Wrong offline study")
        for arm, row in data["results"].items():
            if mode == "compile":
                stats = row["stats"]
                require(row["object_sha256"] == sha(path.parent/(arm+".hsaco"))
                        and stats["wavefront_size"] == 64 and not any(stats[k] for k in (
                            "vgpr_spill_count", "sgpr_spill_count", "scratch", "shared",
                            "private_segment_fixed_size")), "Unexpected gfx90a object")
            else:
                require(row == dict(rows=1232, exact_ids=9856, exact_logits=9856, ties=114, fixture=FIXTURE),
                        "Missing selector replay")
        proof[mode] = sha(path)
    return proof


def payload(builds, record):
    members = package.payload(builds, None, record, extra_scripts=EXTRA, extra_sites=sites.ARMS[1:])
    for name, data in members:
        if name not in ("MINI-STUDY.md", "scripts/mini_study_dry.py", "scripts/mini_study_cases.py",
                        "scripts/mini_headroom.py", "scripts/mini_diagnostic.py", "scripts/mini_trace.py"):
            yield name, data
    yield "MINI-WAVE64.md", (ROOT/"MINI-WAVE64.md").read_bytes()


def freeze(work, inputs, out):
    require(digest(read(inputs)) == INPUTS, "Wrong private inputs")
    record = plan(work/"sites")
    record["offline"] = evidence(work, record)
    return package.write_archive(out, record, payload(work/"sites", record), filename=ARCHIVE)


def rehearse(release, inputs, out, checksum):
    checkout, manifest = package.extract_archive(release, out, checksum, filename=ARCHIVE)
    subprocess.run([sys.executable, "-B", "-m", "scripts.mini_wave64_dry", manifest,
                    str(inputs.resolve()), str((out/"evidence").resolve())], cwd=checkout, check=True,
                   env=dict(os.environ, PYTHONPATH=str(checkout.resolve()), PYTHONNOUSERSITE="1",
                            HF_HUB_OFFLINE="1", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                            HIP_VISIBLE_DEVICES=""))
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
