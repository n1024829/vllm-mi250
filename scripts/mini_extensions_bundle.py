"""Pack the isolated Mini experiments with both frozen sites. No checkpoints or run data."""
import argparse
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import tarfile

from cdna2.io import sha
from cdna2.models import ROOT
from scripts.conv_tail_stage import prepare
from scripts.dspark_pair import require

DRIVERS = (
    "runtime.sh", "rocm-python.sh", "mini_extensions.py", "mini_width_study.py", "conv_tail_study.py",
    "conv_tail_stage.py", "prefill_stage.py", "mi210/long_cache.py", "dspark_device.py",
    "dspark_pair.py", "dspark_native_proof.py", "dspark_fake.py", "dspark_simulation.py", "cpu_dspark.py",
)
FIXED = (
    "pyproject.toml", "licenses/LICENSE-2.0.txt", "licenses/NOTICE.txt", "MINI-EXTENSIONS.md",
    "tests/inkling_helpers/inkling_api_contract.py", "tests/inkling_helpers/inkling_api_preflight.py",
    "tests/inkling_helpers/mini_probe.py", "tests/inkling_helpers/mini_locks.json",
    "tests/inkling_helpers/mini_cases.py", "tests/tiers/model/api_requests.json",
    "configs/dspark-workloads.json",
)


def payload(builds):
    sites = prepare(builds)
    # Keep the same package namespace and lockfiles as the control, with the
    # current controller first on PYTHONPATH and the frozen AMD plugin second.
    source = {name: ROOT / name for name in FIXED}
    source.update({"scripts/"+s: ROOT / "scripts" / s for s in DRIVERS})
    for arm in sites:
        path = builds / arm
        for file in path.rglob("*"):
            if file.is_dir() or "__pycache__" in file.parts:
                continue
            relative = file.relative_to(path).as_posix()
            require(relative.startswith("site/") or relative == "build.json" or file.suffix == ".whl",
                    "Unexpected build payload")
            source[f"builds/{arm}/{relative}"] = file
            if arm == "control" and relative.startswith("site/cdna2/") and file.suffix in (".py", ".json"):
                name = relative.removeprefix("site/")
                source[name] = ROOT / name
    for module in ("mini_width", "mini_kv", "conv_tail", "linear_rotation", "linear_timing", "verifier_routes"):
        name = f"cdna2/{module}.py"
        source[name] = ROOT / name
    for name, file in sorted(source.items()):
        require(file.is_file() and not file.is_symlink() and "private" not in name.lower()
                and file.suffix not in (".safetensors", ".bin", ".pt", ".pyc")
                and file.stat().st_size <= 16*1024**2, f"Unexpected file {file}")
        data = file.read_bytes()
        if name.endswith(".sh"):
            data = data.replace(b"\r\n", b"\n")
        yield name, data


def pack(builds, archive):
    files = dict(payload(builds))
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                for name, data in files.items()).encode()
    archive.parent.mkdir(parents=True, exist_ok=True)
    checksum = archive.with_name(archive.name + ".sha256")
    require(not checksum.exists(), "Choose a fresh package")
    with archive.open("xb") as dest, gzip.GzipFile(fileobj=dest, mode="wb", filename="", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                tar.addfile(info, BytesIO(data))
    with tarfile.open(archive) as tar:
        require(tar.getnames() == list(files)
                and all(m.isfile() and tar.extractfile(m).read() == files[m.name] for m in tar),
                "Archive readback mismatch")
    value = sha(archive)
    checksum.write_text(f"{value}  {archive.name}\n", encoding="utf8", newline="\n")
    return dict(files=len(files), sha256=value, bytes=archive.stat().st_size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    print(pack(args.builds, args.archive))
