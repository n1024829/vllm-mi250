"""Freeze and verify a private-input-free Mini study bundle. Offline only."""
import argparse
import hashlib
from pathlib import Path
import re
import stat
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from cdna2 import dspark, mini_kv_dspark as joint
from cdna2.io import canonical, digest, read, sha
from cdna2.models import ROOT, models, MINI
from cdna2.runtime import runtime
from scripts import mini_dspark_bench as bench, mini_dspark_stage, mini_kv_plan
from scripts.dspark_pair import require
from scripts.mini_study import INPUTS, policy

PACKED = ROOT/"runs/mini-sampling-1217/packed"
ORDINARY = ROOT/"runs/mini-kv-1215/fused"
SCRIPTS = """dspark_device.py dspark_pair.py mini-mi210-linear.json mini_dspark_stage.py
mini_dspark_bench.py mini_kv_plan.py mini_kv_stage.py prefill_stage.py verifier_select.py
verifier_stage.py mi210/long_cache.py mini_study.py mini_study_driver.py mini_study_device.py
mini_study_package.py mini_study_cases.py mini_study_dry.py mini_trace.py mini_diagnostic.py
mini_headroom.py""".split()


def make_plan(packed, ordinary=None):
    sites = mini_dspark_stage.prepare(packed, bf16_only=ordinary is None)
    servers = {"short": {}, "long": {}}
    for arm in sites:
        for sampler in joint.SAMPLERS:
            for phase, length in (("short", 4096), ("long", joint.LONG)):
                cfg = bench.settings_for(Path("packed"), sites, arm, sampler, length)
                cfg["site"] = Path(cfg["site"]).as_posix()
                servers[phase][arm+"/"+sampler] = cfg
    if ordinary is not None:
        pair = mini_kv_plan.plan(ordinary, "4k-graph")
        for kind, settings in pair["sites"].items():
            arm = "bf16" if kind == "control" else "int8"
            servers["short"][arm+"/ordinary"] = dict(
                settings, argv=pair["argv"], image=pair["image"], length=4096,
                site=f"ordinary/{kind}/site", target=arm, sampler="ordinary")
    return dict(policy=policy(), servers=servers, runtime=runtime(), target=models()[MINI]["revision"],
                draft=dspark.draft_lock(), mixed=ordinary is not None, execution_authorized=False)


def cpu_evidence(packed, plan):
    ids = {name.split("/")[0]: s["site_sha256"] for name, s in plan["servers"]["long"].items()}
    paths = ("replay.json", "pages.json", "sampling.json", "compile/summary.json", "weights/summary.json")
    replay, pages, sample, comp, weights = [read(packed/name) for name in paths]
    for record in (replay, pages, sample, comp, weights):
        require(record["device_execution"] is False, "Expected offline evidence")
        if record is not sample:
            require(all(record.get("builds", record.get("sites"))[arm] == value for arm, value in ids.items()),
                    "Inconsistent build evidence")
    require(replay["complete"] and replay["script"] == sha(ROOT/"scripts/mini_dspark_cpu.py")
            and replay["draft"] == plan["draft"]["sha256"]
            and replay["target"] == next(f["sha256"] for f in models()[MINI]["files"]
                                         if f["name"].startswith("model-"))
            and replay["temperature"] == 1, "Stale model replay")
    for arm in ids:
        for sampler in joint.SAMPLERS:
            for prompt in ("counting", "prose", "code", "boundary"):
                row = replay["cases"][f"{arm}/{prompt}/{sampler}"]
                require(row["emitted"] == 24 and row["batch_match"] == 7, "Incomplete replay")
        layouts = [v for v in pages["layouts"] if v["arm"] == arm]
        require({v["order"] for v in layouts} == {"LBHNC", "LBNHC"} and all(
            v["checks"]["shared"] == 262144 and v["checks"]["reset"] == 0 and
            v["checks"]["partial"] == 245760 and v["checks"]["draft_full"] == 65536 and
            v["checks"]["target_full"] == 65536 for v in layouts), "Missing prefix fault checks")
    require(sample["rejected"] == 28 and sample["bonus"] == 4 and pages["rejection_slot_cases"] == 32,
            "Incomplete rejection replay")
    require(comp["source"] == weights["source"] == sha(ROOT/"scripts/mini_dspark_kernels.py")
            and comp["triton"] == weights["triton"] == "3.9.0" and len(weights["replay"]) == 12
            and sum(bool(x["real_weights"]) for x in weights["replay"]) == 8, "Stale kernel replay")
    for kind, count in (("bf16", 8), ("packed", 2), ("mixed", 13)):
        if kind == "mixed" and not plan["mixed"]:
            continue
        path = packed/"compile" if kind != "bf16" else packed/"compile/control"
        require(len(comp[kind]) == count and all(sha(path/(k+".hsaco")) == row["sha256"]
                for k, row in comp[kind].items()), "Missing gfx90a code object")
    return {name: sha(packed/name) for name in paths}


def payload(packed, ordinary, plan, *, extra_scripts=(), extra_sites=()):
    files = {"scripts/"+name: ROOT/"scripts"/name for name in [*SCRIPTS, *extra_scripts]}
    for path in (ROOT/"cdna2").rglob("*"):
        if path.suffix in (".py", ".json"):
            files[path.relative_to(ROOT).as_posix()] = path
    for name in ("licenses/NOTICE.txt", "licenses/LICENSE-2.0.txt", "MINI-STUDY.md"):
        files[name] = ROOT/name
    for name, root, arms in (("packed", packed, ["control","bf16", *extra_sites]+(["int8"] if ordinary else [])),
                             ("ordinary", ordinary, ["control", "int8"])):
        if root is None:
            continue
        for arm in arms:
            folder = root/arm
            wheel = read(folder/"build.json")["wheel"]
            for path in [folder/"build.json", folder/wheel, *(folder/"site").rglob("*")]:
                if path.is_file() and "__pycache__" not in path.parts:
                    files[name+"/"+path.relative_to(root).as_posix()] = path
    for name, path in files.items():
        require(not path.is_symlink() and path.is_file(), "Unexpected release source")
        yield name, path.read_bytes()
    yield "plan.json", (canonical(plan)+"\n").encode()


def freeze(out, inputs, *, mixed, packed=PACKED):
    require(digest(read(inputs)) == INPUTS, "Private study inputs differ")
    ordinary = ORDINARY if mixed else None
    plan = make_plan(packed, ordinary)
    plan["offline_evidence"] = cpu_evidence(packed, plan)
    return write_archive(out, plan, payload(packed, ordinary, plan))


def write_archive(out, plan, members, *, filename="mini-study.zip"):
    out.mkdir(parents=True)
    archive = out/filename
    def write(z, name, data):
        member = ZipInfo(name)
        member.external_attr = 0o100644 << 16
        member.create_system = 3
        z.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(archive, "x") as z:
        checks = []
        for name, data in sorted(members):
            write(z, name, data)
            checks.append(hashlib.sha256(data).hexdigest()+"  "+name+"\n")
        write(z, "SHA256SUMS", "".join(checks).encode())
    checksum = sha(archive)
    (out/(filename+".sha256")).write_text(checksum+"  "+filename+"\n", encoding="ascii", newline="\n")
    fingerprint = hashlib.sha256("".join(checks).encode()).hexdigest()
    (out/"manifest.sha256").write_text(fingerprint+"  SHA256SUMS\n", encoding="ascii", newline="\n")
    return dict(archive=checksum, manifest=fingerprint, plan=digest(plan), members=len(checks))


def verify_files(root, fingerprint):
    sums = root/"SHA256SUMS"
    require(sha(sums) == fingerprint, "Wrong release manifest")
    expected = set()
    for line in sums.read_text(encoding="utf8").splitlines():
        checksum, name = line.split("  ", 1)
        require(re.fullmatch(r"[a-zA-Z0-9._+/-]+", name) and not name.startswith("/")
                and ".." not in name.split("/") and name not in expected, "Unsafe manifest member")
        expected.add(name)
        require(sha(root/name) == checksum, "Changed package member: "+name)
    actual = set()
    for path in root.rglob("*"):
        require(not path.is_symlink(), "Unexpected package link")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(actual == expected | {"SHA256SUMS"}, "Unexpected package contents")


def verified_plan(fingerprint):
    require(Path.cwd().resolve() == ROOT, "Run from the extracted root")
    verify_files(ROOT, fingerprint)
    plan = read(ROOT/"plan.json")
    rebuilt = make_plan(ROOT/"packed", ROOT/"ordinary" if plan["mixed"] else None)
    require(canonical(dict(rebuilt, offline_evidence=plan["offline_evidence"])) == canonical(plan),
            "Deployment plan drift")
    return plan


def extract_archive(package, destination, checksum, *, filename="mini-study.zip"):
    """Check the independently recorded digest before invoking any archived Python."""
    archive = package/filename
    require(sha(archive) == checksum and
            (package/(filename+".sha256")).read_text().strip() == checksum+"  "+filename,
            "Wrong archive or sidecar")
    manifest = (package/"manifest.sha256").read_text().split()[0]
    checkout = destination/"checkout"
    destination.mkdir(parents=True)
    checkout.mkdir()
    with ZipFile(archive) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "Duplicate archive member")
        for member in z.infolist():
            name = member.filename
            require(re.fullmatch(r"[a-zA-Z0-9._+/-]+", name) and
                    stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG) and
                    not set(name.split("/")).intersection({"", ".", ".."}), "Unsafe ZIP name")
            path = checkout/name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(z.read(name))
    verify_files(checkout, manifest)
    return checkout, manifest


def rehearse_archive(package, destination, inputs, checksum):
    checkout, manifest = extract_archive(package, destination, checksum)
    import os
    subprocess.run([sys.executable, "-B", "-m", "scripts.mini_study_dry", manifest,
                    str(inputs.resolve()), str((destination/"evidence").resolve())], cwd=checkout, check=True,
                   env=dict(os.environ, PYTHONPATH=str(checkout.resolve()), PYTHONNOUSERSITE="1"))
    verify_files(checkout, manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    pack = commands.add_parser("freeze")
    pack.add_argument("output", type=Path)
    pack.add_argument("inputs", type=Path)
    pack.add_argument("--bf16-only", action="store_true")
    pack.add_argument("--packed", type=Path, default=PACKED, help="Verified packed pair and CPU evidence")
    check = commands.add_parser("verify")
    check.add_argument("manifest")
    dry = commands.add_parser("rehearse")
    dry.add_argument("package", type=Path)
    dry.add_argument("output", type=Path)
    dry.add_argument("inputs", type=Path)
    dry.add_argument("sha256")
    args = cli.parse_args()
    if args.mode == "freeze":
        print(canonical(freeze(args.output, args.inputs, mixed=not args.bf16_only, packed=args.packed)))
    elif args.mode == "rehearse":
        rehearse_archive(args.package, args.output, args.inputs, args.sha256)
    else:
        print(digest(verified_plan(args.manifest)))
