"""Combine the pinned December Mini decode handoff and verifier in a fresh offline tree."""
import argparse
import ast
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from cdna2.io import read, save, sha
from cdna2.models import ROOT
from scripts.dspark_pair import require

# The separate Mini decode study ships sources for the original A/B/AB gates,
# profiles and comparisons. Keep those sources and the original archives intact.
FIXED_SHA = "1eed533912f5314061532824d3d0816af1b5bf4405202bdea7145174d9bfb38b"


def scripts(source):
    return next(ast.literal_eval(n.value) for n in ast.parse(source).body
                if isinstance(n, ast.Assign) and n.targets[0].id == "SCRIPTS")


def combine(archive, dest):
    require(sha(archive) == FIXED_SHA, "Expected the 15 December Mini decode fixed archive")
    with tarfile.open(archive) as tar:
        for item in tar:
            require(item.isfile(), "Expected ordinary source files")
            if not item.name.startswith("staging/") and item.name not in ("plan.json", "SHA256SUMS"):
                tar.extract(item, dest, filter="data")
    # Retain AB support in this isolated package. The main checkout still
    # exposes the original single-fusion variants only.
    mini = (ROOT / "cdna2/mini.py").read_text(encoding="utf8")
    for anchor in ('("A", "B")', '("A", "activation")'):
        require(mini.count(anchor) == 1, "Changed Mini diagnostic guard")
        mini = mini.replace(anchor, anchor[:-1] + ', "AB")')
    (dest / "cdna2/mini.py").write_text(mini, encoding="utf8", newline="\n")
    base = dest / "scripts/parity-handoff.py"
    old = scripts(base.read_text(encoding="utf8"))
    source = (ROOT / "scripts/parity-handoff.py").read_text(encoding="utf8")
    extra = [s for s in old if s not in scripts(source)]
    require("mini_decode_session.py" in extra, "Missing overnight session")
    base.write_text(source.replace("SCRIPTS = (", "SCRIPTS = (" + "".join(f'\n    "{s}",' for s in extra)),
                    encoding="utf8", newline="\n")
    for name in ("cdna2/dspark_observe.py", "cdna2/dspark_worker.py", "cdna2/linear_timing.py",
                 "scripts/dspark_pair.py", "scripts/dspark_device.py", "scripts/rocm-python.sh",
                 "scripts/prefill_stage.py", "scripts/prefill_interpret.py", "MINI-VERIFIER.md",
                 "tests/tiers/cpu/test_verifier.py", "tests/tiers/cpu/test_verifier_round.py"):
        shutil.copyfile(ROOT / name, dest / name)
    for name in scripts(source):
        if name.startswith("verifier_") or name not in old:
            shutil.copyfile(ROOT / "scripts" / name, dest / "scripts" / name)
    for name in ("verifier", "verifier_device", "verifier_ops", "verifier_dispatch", "verifier_routes"):
        shutil.copyfile(ROOT / f"cdna2/{name}.py", dest / f"cdna2/{name}.py")


def invoke(folder, *cmd):
    env = dict(os.environ, PYTHONPATH=str(folder), PYTHONDONTWRITEBYTECODE="1", UV_OFFLINE="1",
               HF_HUB_OFFLINE="1", UV_CACHE_DIR=str(ROOT / ".uv-cache"))
    return subprocess.check_output([sys.executable, "-B", *cmd], cwd=folder, env=env, text=True)


def build(archive, output):
    out = output.resolve()
    out.mkdir(parents=True)
    src, fixed, builds = out / "source", out / "fixed", out / "wheels"
    combine(archive, src)
    for name in ("measured", "control", "A", "B", "AB"):
        folder = fixed / name if name == "measured" else builds / name
        flag = {"A": ["--mini-fusion", "A"], "B": ["--mini-fusion", "B"], "AB": ["--mini-fusion-ab"]}
        invoke(src, "-m", "cdna2.stage", "--offline", "--output", folder, "--profile",
               "measured" if name == "measured" else "mini-parity", *flag.get(name, []))
        print("Built", name, flush=True)
    shutil.copytree(builds / "control", fixed / "mini-parity")
    invoke(src, "scripts/parity-handoff.py", "pack", fixed)
    fusion = out / "fusion.tar.gz"
    with fusion.open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for path in sorted(builds.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    require(not path.is_symlink() and "private" not in path.name.lower()
                            and path.suffix not in (".safetensors", ".bin", ".pt"), "Unexpected payload")
                    info = tarfile.TarInfo(path.relative_to(builds).as_posix())
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    with path.open("rb") as stream:
                        tar.addfile(info, stream)
    (out / "fusion.tar.gz.sha256").write_text(f"{sha(fusion)}  {fusion.name}\n", encoding="utf8", newline="\n")
    source, sites = out / "src", out / "builds"
    for path, dest in ((out / "fixed.tar.gz", source), (fusion, sites)):
        require(sha(path) == Path(str(path)+".sha256").read_text().split()[0], "Changed archive")
        with tarfile.open(path) as tar:
            tar.extractall(dest, filter="data")
    print(invoke(source, "scripts/parity-handoff.py", "verify"))
    control = read(source / "staging/mini-parity/build.json")["site_hash"]
    for arm in ("A", "B", "AB"):
        plan = json.loads(invoke(source, "-m", "scripts.mini_decode_session", sites, arm, "plan"))
        require(plan["execution_authorized"] is False and len(plan["jobs"]) == 19
                and plan["sites"]["control"] == control, "Wrong overnight plan or baseline")
        save(out / f"plan-{arm}.json", plan)
    summary = dict(control=control, execution_authorized=False, fixed=sha(out / "fixed.tar.gz"), fusion=sha(fusion))
    save(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.fixed_archive, args.output)
