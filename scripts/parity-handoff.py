"""Build or verify an offline Mini + DSpark handoff. Never launches a job."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

from cdna2.backend import read_tree
from cdna2.io import read, sha
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from cdna2.stage import NOTICES, check_tree

PROFILES = ("measured", "mini-parity")
# Pass explicit files to pytest. test_expert_paths parametrizes only Small
# and Ergo, even on a one-die host with just the Mini checkpoint mounted.
MINI_TESTS = {
    "runtime_cpu": ("compiler", "dspark", "inkling_parser", "inkling_renderer", "loop_config", "processing"),
    "gpu": ("device", "dspark", "nv_quantize", "review_gpu"),
    "architecture": ("attention", "cdna2", "cdna2_prodshape", "core_ops", "m_independent", "moe", "tiny_model"),
    "model": ("serving",),
}
SCRIPTS = (
    "parity-handoff.py",
    "runtime.sh",
    "smoke-stock.sh",
    "rocm-python.sh",
    "mini-mi210-linear.json",
    "review-compile.py",
    "parity-interpret.py",
    "dspark-compile.py",
    "dspark_triton.py",
    "dspark_interpret.py",
    "dspark-rehearse.py",
    # The bundled CPU tests import these experiments. No extra jobs enter plan().
    "cpu_responses.py",
    "cpu_response_quality.py",
    "cpu_reference.py",
    "cpu_dspark.py",
    "cpu_scheduler.py",
    "cpu_prefill.py",
    "cpu_fusion.py",
    "cpu_context.py",
    "paired_report.py",
    "dspark_skip.py",
    "dspark_cost.py",
    "dspark_device.py",
    "dspark_fake.py",
    "dspark_native_proof.py",
    "dspark_pair.py",
    "dspark_simulation.py",
    "dspark_summary.py",
    "dspark_candidates.py",
    "dspark_cache_cpu.py",
    "dspark_policy.py",
    "dspark_workloads.py",
    "intuit_study.py",
    "mini_screen.py",
    "mini_kv_layout.py",
    "mini_kv_plan.py",
    "mini_kv_probe.py",
    "mini_kv_stage.py",
    "intuit_cpu.py",
    "fusion_dry.py",
    "fusion_bench.py",
    "fusion-hardware.sh",
    "prefill_bench.py",
    "prefill_stage.py",
    "verifier_select.py",
    "verifier_stage.py",
    "verifier_study.py",
    "verifier_round.py",
    "verifier_rehearse.py",
    "verifier_launcher.py",
    "verifier_harness.py",
    "verifier_history.py",
    "verifier_compile.py",
    "verifier_interpret.py",
    "prefill_compile.py",
    "prefill_interpret.py",
    "fusion_compile.py",
    "fusion_interpret.py",
    "fusion_reference.py",
    "prefill-hardware.sh",
    "mini-contract-check.py",
    "mi210/control.py",
    "mi210/exporter.py",
    "mi210/gates.py",
    "mi210/reasoning.py",
    "mi210/native.py",
    "mi210/decode_profile.py",
    "mi210/decode_trace.py",
    "mi210/fake_decode.py",
    "mi210/rehearse_native.py",
    "mi210/diagnostics.py",
    "mi210/ergo_drift.py",
    "mi210/expert_steps.py",
    "mi210/held_out.py",
    "mi210/long_cache.py",
    "mi210/long_decode.py",
    "mi210/long_prefill.py",
    "mi210/prefill_scan.py",
    "mi210/short_pair.py",
    "mi210/short_reduce.py",
    "mi210/small_rows.py",
    "mi210/rehearse.py",
    "mi210/bin/docker",
    "review-replicas.py",
)


def inventory(root):
    if (root / "cdna2/mini_width.py").is_file():
        for name in ("conv_tail_stage", "conv_tail_study", "mini_extensions", "mini_width_study", "rotation_cpu"):
            yield root / f"scripts/{name}.py"
    if (root / "INTUIT-DSPARK.md").is_file():
        yield root / "INTUIT-DSPARK.md"
    for name in (
        "MINI-VERIFIER.md",
        ".gitattributes",
        "MANIFEST.in",
        "pyproject.toml",
        "READINESS.md",
        "TESTING.md",
        "configs/dspark-hypothetical.json",
        "configs/dspark-workloads.json",
        "prompts/dspark-handoff.md",
        "prompts/mi210-parity.md",
        "prompts/mi210-diagnostics.md",
        "prompts/mi210-next.md",
        "licenses/LICENSE-2.0.txt",
        "licenses/NOTICE.txt",
    ):
        yield root / name
    for name in SCRIPTS:
        yield root / "scripts" / name
    for name in ("tests", "cdna2", "plugin", "configs"):
        for path in sorted((root / name).rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlink: {path}")
            if path.suffix not in (".py", ".json") or "__pycache__" in path.parts:
                continue
            if name == "configs" and not path.name.endswith(".example.json"):
                continue
            if name == "tests" and (
                path.name.startswith(("test_dflash", "test_tiny_ergo", "test_mistral5"))
                or path.name in ("test_reference.py", "test_expert_paths.py")
                or "small_model" in path.parts
            ):
                continue
            yield path


def attest(root, builds):
    check_tree(root / "plugin/cdna2_inkling", "stock")
    sites, sources = {}, {}
    for profile in PROFILES:
        site = builds / profile / "site"
        build = read(site.parent / "build.json")
        if build.get("diagnostic") != (profile if profile == "mini-parity" else None):
            raise ValueError(f"Wrong profile {profile}")
        if profile == "mini-parity" and build.get("attention_sha256") != sha(site / "cdna2_inkling/ops/attention.py"):
            raise ValueError("Mini parity attention drift")
        sites[profile] = verified_site(site)
        for name in NOTICES:
            matches = list(site.glob("*.dist-info/licenses/" + name))
            if len(matches) != 1 or sha(matches[0]) != sha(root / "licenses" / name):
                raise ValueError(f"Backend notice mismatch in {profile}: {name}")
        sources[profile] = check_tree(site / "cdna2_inkling", profile)
        for p in (root / "cdna2").rglob("*"):
            if p.suffix in (".py", ".json") and sha(p) != sha(site / p.relative_to(root)):
                raise ValueError(f"Controller and packaged source differ at {p}")
    changed = [key for key, data in sources["measured"].items() if data != sources["mini-parity"][key]]
    if changed != ["ops/attention.py"]:
        raise ValueError(f"Unexpected backend difference {changed}")
    if read_tree(root / "plugin/profiles/mini_parity") != {"ops/attention.py": sources["mini-parity"]["ops/attention.py"]}:
        raise ValueError("Plugin parity source differs from the staged module")
    return sites


def plan(root):
    """Dependency hints for the future bounded supervisor. Never start a VM here."""
    jobs = []

    def add(name, args, needs=(), *, profile="mini-parity", cpu=False):
        command = ["bash", "scripts/rocm-python.sh"] + (["--cpu"] if cpu else []) + args
        jobs.append(dict(name=name, profile=profile, needs=list(needs), argv=command))

    def tests(tier, needs, *, mode=None, witness=False):
        label = "witness" if witness else (f"model-{mode}" if mode else tier)
        files = [f"tests/tiers/{tier}/test_{name}.py" for name in MINI_TESTS[tier]]
        if not files or not all((root / name).is_file() for name in files):
            raise ValueError(f"Missing {tier} tests")
        if witness:
            files = ["tests/tiers/architecture/test_attention.py::test_mini_attention_rows"]
        extra = ["--mini-mode", mode, "--checkpoint", "/model", "--tp", "1"] if mode else []
        if tier == "architecture" and not witness:
            extra += ["-k", "not test_mini_attention_rows"]  # Already required separately.
        add(
            label,
            [
                "-m",
                "pytest",
                "--tier",
                tier,
                *files,
                *extra,
                "-q",
                "-s",
                f"--mini-collection=/results/{label}.collection.json",
                f"--junitxml=/results/{label}.xml",
            ],
            needs,
            cpu=tier == "runtime_cpu",
        )

    tests("runtime_cpu", [])
    jobs.append(
        dict(
            name="register",
            profile="mini-parity",
            needs=["runtime_cpu"],
            argv=["bash", "scripts/smoke-stock.sh", "staging/mini-parity/site", "--gfx90a"],
        )
    )
    tests("architecture", ["register"], witness=True)
    tests("gpu", ["register"])
    tests("architecture", ["witness"])
    base = ["architecture", "gpu"]
    for name, mode, extra in (
        ("trace-eager", "eager", []),
        ("trace-graph", "decode-graph", []),
        ("trace-unsplit", "eager", ["--unsplit"]),
        ("chunked", "eager", ["--chunked"]),
    ):
        add(
            name,
            [
                "-m",
                "cdna2.layer_probe",
                "--checkpoint",
                "/model",
                "--mode",
                mode,
                *extra,
                "--output",
                f"/results/{name}",
            ],
            base,
        )
        if name != "chunked":
            add(name + "-check", ["-m", "cdna2.parity_check", f"/results/{name}"], [name])
    for mode in ("eager", "decode-graph"):
        tests("model", base, mode=mode)
    # This queue is conservative. Never advance automatically past failed model gates.
    needs = [
        "chunked",
        "trace-eager-check",
        "trace-graph-check",
        "trace-unsplit-check",
        "model-eager",
        "model-decode-graph",
    ]
    for name, mode, extra in (
        ("smoke", "eager", ["--smoke"]),
        ("eager", "eager", []),
        ("graph", "decode-graph", ["--eager-results", "/results/eager"]),
    ):
        add(
            name,
            [
                "-m",
                "cdna2.spec_bench",
                "--method",
                "dspark",
                "--mode",
                mode,
                "--mtp",
                "/mtp",
                "--checkpoint",
                "/model",
                "--blocks",
                "5",
                "--output",
                f"/results/{name}",
                *extra,
            ],
            needs,
        )
        needs = [name]
    seen = set()
    for job in jobs:
        if (not set(job["needs"]) <= seen or job["name"] in seen
                or any(word in str(job).lower() for word in ("dflash", "ergo", "small", "test_expert_paths"))):
            raise ValueError("Bad dependency, duplicate or out-of-scope job")
        seen.add(job["name"])
    if len(jobs) != 17:
        raise ValueError("Review Mini job inventory")
    return jobs


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def pack(builds):
    archive = builds.with_name(builds.name + ".tar.gz")
    files = {}

    def include(name, path):
        if (
            path.is_symlink()
            or not path.is_file()
            or name in files
            or "private" in name.lower()
            or path.stat().st_size > 16 * 1024**2
            or path.suffix in (".safetensors", ".pt", ".bin")
        ):
            raise ValueError(f"Unexpected file {path}")
        files[name] = path.read_bytes()

    sites = attest(ROOT, builds)
    for path in inventory(ROOT):
        include(path.relative_to(ROOT).as_posix(), path)
    for profile in PROFILES:
        folder = builds / profile
        for path in [
            folder / "build.json",
            folder / read(folder / "build.json")["wheel"],
            *sorted((folder / "site").rglob("*")),
        ]:
            if not path.is_dir() and "__pycache__" not in path.parts:
                include("staging/" + path.relative_to(builds).as_posix(), path)
    files["plan.json"] = encode(dict(execution_authorized=False, sites=sites, jobs=plan(ROOT)))
    checksums = {name: digest(data) for name, data in files.items()}
    files["SHA256SUMS"] = "".join(f"{v}  {k}\n" for k, v in sorted(checksums.items())).encode()
    with archive.open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, data in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.mode = 0o755 if name.endswith((".sh", "/bin/docker")) else 0o644
                tar.addfile(entry, io.BytesIO(data))
    with tarfile.open(archive, "r:gz") as tar:
        if tar.getnames() != sorted(files):
            raise ValueError("Archive inventory mismatch")
        for entry in tar:
            if not entry.isfile() or tar.extractfile(entry).read() != files[entry.name]:
                raise ValueError(f"Archive round trip failed: {entry.name}")
    checksum = sha(archive)
    with Path(str(archive) + ".sha256").open("x", encoding="utf-8", newline="\n") as f:
        f.write(f"{checksum}  {archive.name}\n")
    print(
        json.dumps(
            dict(
                archive=archive.name,
                sha256=checksum,
                bytes=archive.stat().st_size,
                members=len(files),
                sites=sites,
            ),
            indent=2,
        )
    )


def verify(root):
    if root.resolve() != ROOT.resolve():
        raise ValueError("Verify from the freshly extracted checkout using PYTHONPATH=.")
    entries = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    paths = {
        p.relative_to(root).as_posix(): sha(p)
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p != root / "SHA256SUMS"
    }
    if entries != [f"{v}  {k}" for k, v in sorted(paths.items())] or any(
        p.is_symlink() for p in root.rglob("*")
    ):
        raise ValueError("Changed or unexpected file in extracted handoff")
    sites = attest(root, root / "staging")
    if read(root / "plan.json") != dict(execution_authorized=False, sites=sites, jobs=plan(root)):
        raise ValueError("Queue or profile mismatch")
    print(f"Verified {len(paths)} payload files, both sites and {len(plan(root))} job definitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "verify", "plan"))
    parser.add_argument("builds", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "pack":
        if args.builds is None:
            parser.error("Supply the directory containing both freshly staged builds")
        pack(args.builds)
    elif args.action == "verify":
        verify(ROOT)
    else:
        print(encode(plan(ROOT)).decode(), end="")
