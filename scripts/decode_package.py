"""Overlay only reviewed queue files on the sealed Mini short-eager package."""
import argparse
import gzip
import io
from pathlib import Path
import tarfile

from cdna2.io import sha
from cdna2.models import ROOT
from scripts.dspark_pair import require

PARENT = "2096caecbd7e84d5f441490f9830e738f7e5cbb22b3e43c36b1906cf265fbbbc"
UPDATE = {"scripts/mi210/control.py", "scripts/rocm-python.sh"}
ADD = {"scripts/" + p for p in (
    "mini_sensitivity.py", "mini_fixtures.py", "mini-sensitivity.json", "mini_sensitivity_device.py",
    "mini_loader.py", "mini_loader_device.py", "mini-loader-hardware.sh",
    "loop_down.py", "loop_down_cpu.py", "loop_down_device.py", "loop_down_ops.py", "loop-down.sh",
    "mi210/decode_jobs.py", "mi210/decode_queue.py", "mi210/rehearse_decode.py",
    "mi210/startup_audit.py", "mi210/weight_recheck.py",
)}


def package(parent, out):
    require(sha(parent) == PARENT, "Unreviewed parent package")
    out.mkdir()
    root = out / "source"
    with tarfile.open(parent) as src:
        src.extractall(root, filter="data")
    index = root / "SHA256SUMS"

    def files():
        return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file() and p != index}

    def manifest(items):
        return "".join(f"{items[k]}  {k}\n" for k in sorted(items))

    before = files()
    require(index.read_text() == manifest(before) and not ADD.intersection(before) and UPDATE <= before.keys(),
            "Unexpected parent inventory")
    for name in ADD | UPDATE:
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(), "Missing queue source")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if name.endswith(".py"):
            compile(data, name, "exec")
        (root / name).write_bytes(data)
    after = files()
    require({k for k, v in after.items() if before.get(k) != v} == ADD | UPDATE, "Unexpected overlay")
    index.write_bytes(manifest(after).encode())
    archive = out / "decode.tar.gz"
    with archive.open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as z, tarfile.open(
        mode="w", fileobj=z
    ) as tar:
        for name in [*sorted(after), "SHA256SUMS"]:
            data = (root / name).read_bytes()
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755 if name.endswith(".sh") or name == "scripts/mi210/bin/docker" else 0o644
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    (out / "decode.tar.gz.sha256").write_bytes(f"{sha(archive)}  {archive.name}\n".encode())
    print(sha(archive))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("out", type=Path)
    package(**vars(cli.parse_args()))
