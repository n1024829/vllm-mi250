"""Build a private offline rehearsal. Never package the private prompt file."""
import argparse
import ast
from itertools import chain
from pathlib import Path
from unittest.mock import patch

from cdna2.io import digest, read, save, sha
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts import mini_headroom, mini_load_dry, mini_load_package, mini_study_package as package
from scripts.dspark_pair import require
from scripts.mi210 import chunk_device, chunk_report, chunk_sites, sampler_repeat
from scripts.mini_load_device import reduce_phase
from scripts.mini_study import INPUTS
from scripts.mini_study_dry import Synthetic

NAME = "mini-chunks.zip"
EXTRA = ["mi210/"+name+".py" for name in
         ("chunk_sites", "chunk_device", "chunk_report", "sampler_repeat", "chunk_package")]


def kernels(path):
    return {n.name: ast.dump(n) for n in ast.parse(path.read_bytes()).body
            if isinstance(n, ast.FunctionDef) and n.decorator_list}


def freeze(work, out):
    builds, chunks = work/"sites", work/"chunks"
    plan = read(chunks/"plan.json")
    plan["base"] = package.make_plan(builds)
    identities = chunk_sites.sites.prepare(builds)
    require(identities["bf16"] == plan["parent"], "Changed BF16 base")
    for mode in ("compile", "replay"):
        path = work/"offline"/mode/"summary.json"
        evidence = read(path)
        require(evidence["device_execution"] is False and evidence["compiler"] == "3.9.0"
                and evidence["source"] == sha(ROOT/"scripts/mini_load_kernels.py")
                and evidence["builds"] == identities, "Unmatched offline evidence")
        if mode == "compile":
            require(len(evidence["objects"]) == 12 and all(
                obj["stats"]["mfma"] and not obj["stats"]["scratch"] and not obj["stats"]["vgpr_spill_count"]
                and sha(path.parent/(key+".hsaco")) == obj["sha256"]
                for key, obj in evidence["objects"].items()), "Incomplete compile")
        else:
            require(len(evidence["replay"]) == 20 and sum(r["exact_words"] for r in evidence["replay"]) == 869376,
                    "Incomplete replay")
        plan[mode] = sha(path)
    op = chunk_sites.sites.OPS
    reference = kernels(builds/"prefill/site"/op)
    for arm in chunk_sites.ARMS:
        require(verified_site(chunks/arm/"site") == plan["sites"][arm]
                and kernels(chunks/arm/"site"/op) == reference, "Kernel drift")
    def members():
        for arm in chunk_sites.ARMS:
            folder = chunks/arm
            for path in [folder/"build.json", folder/read(folder/"build.json")["wheel"], *(folder/"site").rglob("*")]:
                if path.is_file() and "__pycache__" not in path.parts:
                    require(not path.is_symlink(), "Unexpected link")
                    yield "chunks/"+path.relative_to(chunks).as_posix(), path.read_bytes()
    base = package.payload(builds, None, plan, extra_scripts=[*mini_load_package.EXTRA, *EXTRA])
    return package.write_archive(out, plan, chain(base, members()), filename=NAME)


def verify(manifest):
    package.verify_files(ROOT, manifest)
    plan = read(ROOT/"plan.json")
    require(plan["execution_authorized"] is False and digest(plan["base"]) == digest(package.make_plan(ROOT/"packed"))
            and set(plan["sites"]) == set(chunk_sites.ARMS)
            and plan["order"] == [list(chunk_sites.ARMS), list(reversed(chunk_sites.ARMS))]
            and all(verified_site(ROOT/"chunks"/arm/"site") == value for arm, value in plan["sites"].items()),
            "Different package")
    return plan


def rehearse(manifest, inputs, out):
    plan = verify(manifest)
    require(digest(inputs) == INPUTS, "Changed input")
    out.mkdir(parents=True)
    with (patch("socket.socket", side_effect=AssertionError("No network")),
          patch("subprocess.Popen", side_effect=AssertionError("No launch"))):
        driver = Synthetic(inputs, plan["base"]["servers"])
        status = mini_headroom.run(driver, out/"long", 60000, clock=lambda: 0, chunk_probe=True)
        require(status["complete"] and status["synthetic"] and status["site"] == plan["long_site"],
                "Long dry run failed")
        for i, (index, n) in enumerate(chunk_report.matrix(0)[:24]):
            item = chunk_device.prompt(inputs, index, n)
            spec = dict(kind="prefill", length=n, clients=1, seed=181221)
            reduce_phase(*mini_load_dry.fixture(out/f"short-{i}", [item], spec, 7))
        records, reviews = [], {}
        for seed, arm in sampler_repeat.JOBS:
            batches = []
            for j, (mode, group, items) in enumerate(sampler_repeat.matrix(inputs["cases"])):
                spec = dict(kind="fixed" if mode == "fixed" else "application", clients=len(items), seed=seed)
                data = reduce_phase(*mini_load_dry.fixture(out/f"{seed}-{arm}-{j}", items, spec, 7))
                b, m = data["proof"], data["metrics"]
                b.update(group=group, mode=mode, accepted=m["accepted_by_position"],
                         steps=m["steps"], emitted=m["emitted_per_step"], overlap=m["decode_fraction"][-1])
                batches.append(b)
                if mode == "natural":
                    for req in b["requests"]:
                        reviews[seed, arm, len(items), req["prompt"]] = "correct"
            records.append(dict(seed=seed, arm=arm, batches=batches, site=plan["parent"], peak=1, graphs={"8": 1}))
        comparison = sampler_repeat.evaluate(records, inputs["cases"], reviews)
        require(not comparison["eligible_for_review"], "Synthetic tie promoted")
    save(out/"dry.json", dict(synthetic=True, device_execution=False, long=status["complete"],
                              unique_short=24, sampler_requests=len(reviews)*2, comparison=comparison))
    package.verify_files(ROOT, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "dry"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest")
    args = parser.parse_args()
    if args.mode == "freeze":
        print(freeze(args.source, args.out))
    else:
        rehearse(args.manifest, read(args.source), args.out)
