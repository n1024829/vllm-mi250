"""Build a deterministic, weight-free MI210 handoff from the checked site and source."""

import argparse
import gzip
import io
import tarfile
from pathlib import Path

from cdna2.io import read, sha
from cdna2.runtime import verified_site
from cdna2.stage import BACKEND, NOTICES, check_tree


def bundle(build, output):
    site = build / "site"
    fingerprint = verified_site(site)
    manifest = read(build / "build.json")
    if "dspark.py" not in manifest["backend_files"]:
        raise ValueError("Rebuild with DSpark support")
    files = {}
    for name in (
        "README.md",
        "READINESS.md",
        "TESTING.md",
        "pyproject.toml",
        "vendor/upstream.json",
        *("vendor/" + name for name in NOTICES),
        "scripts/runtime.sh",
        "scripts/rocm-python.sh",
        "scripts/smoke-stock.sh",
        "scripts/mini-mi210-linear.json",
        "scripts/dflash-compile.py",
        "scripts/dspark-mi210.sh",
        "tests/conftest.py",
        "tests/tiers/runtime_cpu/conftest.py",
    ):
        files[name] = Path(name)
    for name in check_tree(BACKEND, "stock"):
        files["vendor/cdna2_inkling/" + name] = BACKEND / name
    for path in Path("scripts").glob("dspark*.py"):
        files[path.as_posix()] = path
    for tier in ("runtime_cpu", "gpu"):
        for name in ("test_dspark.py", "test_dflash.py"):
            path = Path("tests/tiers") / tier / name
            files[path.as_posix()] = path
    for path in Path("cdna2").rglob("*"):
        if path.suffix in (".py", ".json", ".patch"):
            if sha(path) != sha(site / path):
                raise ValueError(f"Controller differs from verified site: {path}")
            files[path.as_posix()] = path
    for path in [build / "build.json", build / manifest["wheel"], *site.rglob("*")]:
        if path.is_file() and "__pycache__" not in path.parts:
            files["staging/dspark-a/" + path.relative_to(build).as_posix()] = path

    data = {}
    for name, path in sorted(files.items()):
        if (
            path.is_symlink()
            or path.stat().st_size > 2 << 20
            or path.suffix not in (".json", ".py", ".patch", ".sh", ".md", ".toml", ".txt", ".whl", "")
        ):
            raise ValueError(f"Unexpected file: {path}")
        data[name] = path.read_bytes()
        if name.endswith(".sh") and b"\r" in data[name]:
            raise ValueError(f"Use LF endings: {path}")
    with output.open("xb") as dest, gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name, body in data.items():
                info = tarfile.TarInfo(name)
                info.size = len(body)
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                archive.addfile(info, io.BytesIO(body))
    with tarfile.open(output) as archive:
        assert archive.getnames() == list(data)
        for entry in archive:
            assert entry.isfile() and archive.extractfile(entry).read() == data[entry.name]
    print(f"{len(data)} files, {output.stat().st_size} bytes, site {fingerprint}")
    print(f"{sha(output)}  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("staging/dspark-a"))
    parser.add_argument("--output", type=Path, required=True)
    bundle(**vars(parser.parse_args()))
