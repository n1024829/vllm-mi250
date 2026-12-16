"""Create a new, sealed MI210 extraction without changing the live or zero-budget handoffs."""

import argparse
import gzip
import io
from pathlib import Path
import tarfile
from zipfile import ZipFile

from cdna2.io import sha
from cdna2.models import ROOT
from scripts.dspark_pair import require
from scripts.prefetch_bench import verify
from scripts.prefetch_predictive import build

BASE = "6d0fc87405e70e6aeccae03bb86bcd8f79326db236c889a7f765f087a89b70ad"
COMPONENT = "91b0bf875a9d318c1fff68c3bb5ac716cc81457f94612d0fa3e56a5db0f079ed"
REVIEWED = {
    "scripts/mi210/gates.py": "d0f130de539083ccd608798fd3a76528308ef61974a0da5f2f51ca6be43a7b3c",
    "scripts/mi210/native.py": "220f84691edb68816c2f0fd392a08d0160b4f673b50fecb93ea9ec883932bdd5",
    "scripts/mi210/reasoning.py": "051ea77b957317e4f0c2e48bf7a944d5421bc852620c79f04154de98d2a93544",
    "scripts/cpu_responses.py": "8024b069252fd825d9eaa55e212280bfb1960b691e51c7e5af92649733afa706",
    "tests/inkling_helpers/mini_probe.py": "8e1be47deb253c142b880a688eaf4cd7bceb23ba9dddb04299618569a4ffaef2",
}
EXTRA = (
    "prefetch_predictive.py",
    "mi210/prefetch_jobs.py",
    "mi210/prefetch_queue.py",
    "mi210/prefetch_component.sh",
    "mi210/rehearse_prefetch.py",
)


def package(parent, components, out):
    require(sha(parent) == BASE and sha(components) == COMPONENT, "Wrong parent or component package")
    out.mkdir()
    dest = out / "source"
    with tarfile.open(parent) as src:
        src.extractall(dest, filter="data")
    inventory = dest / "SHA256SUMS"

    def paths():
        return sorted(
            (p for p in dest.rglob("*") if p.is_file() and p != inventory),
            key=lambda p: p.relative_to(dest).as_posix(),
        )

    def hashes():
        return [sha(p) + "  " + p.relative_to(dest).as_posix() for p in paths()]

    require(inventory.read_text().splitlines() == hashes(), "Parent inventory mismatch")
    for name in EXTRA:
        target = dest / "scripts" / name
        require(not target.exists(), "Unexpected parent overlay")
        target.write_bytes((ROOT / "scripts" / name).read_bytes().replace(b"\r\n", b"\n"))
    for name, expected in REVIEWED.items():
        target = dest / name
        require(sha(target) == expected, "Changed parent gate")
        target.write_bytes((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    payload = dest / "scripts/prefetch_payload"
    with ZipFile(components) as src:
        src.extractall(payload)
    verify(payload)
    control = dest / "staging/mini-parity"
    candidate = build(control, dest / "staging/predictive")
    # Only the new extraction accepts this extra plan, for exactly one pinned build.
    verifier = dest / "scripts/verifier_study.py"
    original = verifier.read_text(encoding="utf8")
    anchor = '        validate(job["table"])'
    require(original.count(anchor) == 1, "Changed verifier")
    extra = f'''        if job["variant"]=="predictive":
            from scripts.prefetch_predictive import TABLE
            require(job["table"]==TABLE and job["build"]==plan["build"]=="{candidate}"
                    and not job["fusion"] and plan["concurrency"] in (1,2), "Wrong predictive arm")
        else:
            validate(job["table"])'''
    verifier.write_text(original.replace(anchor, extra), encoding="utf8", newline="\n")
    inventory.write_text("\n".join(hashes()) + "\n", encoding="utf8", newline="\n")
    archive = out / "prefetch.tar.gz"
    with (
        archive.open("xb") as f,
        gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as z,
        tarfile.open(mode="w", fileobj=z) as tar,
    ):
        for p in [*paths(), inventory]:
            name = p.relative_to(dest).as_posix()
            require(
                "private" not in name.lower()
                and p.suffix not in (".safetensors", ".bin", ".pt")
                and not p.is_symlink()
                and p.stat().st_size < 16 * 2**20,
                "Unexpected payload",
            )
            data = p.read_bytes()
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755 if p.suffix == ".sh" or name == "scripts/mi210/bin/docker" else 0o644
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    (out / "prefetch.tar.gz.sha256").write_text(
        f"{sha(archive)}  {archive.name}\n", encoding="utf8", newline="\n"
    )
    print(sha(archive), candidate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "components", "out"):
        p.add_argument(key, type=Path)
    package(**vars(p.parse_args()))
