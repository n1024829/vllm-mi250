"""Prepare a separate runtime lock from a tagged vLLM checkout. Never install or activate it."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from vllm_cdna2.catalog import git_blob_id
from vllm_cdna2.cli.compat import check_nano, check_source, registry_digest
from vllm_cdna2.runtime import runtime, validate_lock


def release_commit(upstream, version):
    """Require a clean release checkout, including the Python files used for the hash."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(
            "Expected an X.Y.Z release. Use vllm_cdna2.cli.compat --drift for development commits."
        )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != upstream.resolve():
        raise ValueError("Point to the root of the vLLM checkout")
    commit = git("rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}")
    if git("rev-parse", "HEAD") != commit:
        raise ValueError(f"Checkout does not match v{version}")
    # Git status alone can miss sparse paths and working-tree line-ending changes.
    tracked = {}
    for row in git("ls-tree", "-r", "-z", commit, "--", "vllm").split("\0"):
        if row.endswith(".py"):
            entry, path = row.split("\t", 1)
            tracked[path] = entry.split()[-1]
    actual = {
        p.relative_to(upstream).as_posix(): git_blob_id(p.read_bytes())
        for p in (upstream / "vllm").rglob("*.py")
    }
    if not tracked or actual != tracked:
        raise ValueError(
            "Expected all vLLM Python files as stored in the tag. Check sparse paths and line endings."
        )
    return commit


def prepare(upstream, site, nano, version, rocm, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh candidate lock path: {output}")
    commit = release_commit(upstream, version)
    fingerprint = check_source(upstream, site, drift=True)
    check_nano(upstream, nano)
    image = registry_digest(f"v{version}-rocm")
    lock = validate_lock(
        dict(
            runtime(),
            vllm=version,
            vllm_commit=commit,
            vllm_python_sha256=fingerprint,
            rocm=rocm,
            stock_image=f"docker.io/vllm/vllm@{image}",
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(lock, stream, indent=2)
        stream.write("\n")
    print(f"Wrote candidate {output}. Confirm the ROCm build and run device checks before promotion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--version", required=True, help="vLLM release number without the v prefix")
    parser.add_argument("--rocm", required=True, help="ROCm major.minor from the candidate image")
    parser.add_argument("--output", required=True, type=Path, help="Fresh path for the proposed lock")
    parser.add_argument("--site", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--nano", type=Path, default=Path(__file__).resolve().parent / "models/mistral5_nano")
    prepare(**vars(parser.parse_args()))
