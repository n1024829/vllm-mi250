"""Build a reproducible, source-only Mistral component handoff from this checkout."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "MISTRAL-LARGE-4.md", "PROVENANCE.md", "licenses/LICENSE-2.0.txt", "licenses/NOTICE.txt",
    "scripts/ml4-mi210.sh", "scripts/runtime.sh",
    "cdna2/data/ml4-mxfp4.lock.json", "cdna2/data/ml4.lock.json", "cdna2/data/ml4-calibration.lock.json",
    "cdna2/data/models.lock.json", "cdna2/data/runtime.lock.json",
    *(f"cdna2/{name}.py" for name in (
        "__init__", "components", "io", "ml4", "ml4_probe", "modelopt", "models", "numerics",
        "packed", "packed_cpu", "packed_ops", "plugin", "quark", "quark_ops", "reference", "runtime", "samples",
    )),
)


def build(path):
    checksum = path.with_name(path.name + ".sha256")
    if path.exists() or checksum.exists():
        raise FileExistsError("Choose a fresh archive and checksum path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name in sorted(FILES):
                source = ROOT/name
                if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
                    raise ValueError(f"Expected local source file {name}")
                data = source.read_bytes()
                entry = tarfile.TarInfo("ml4-mi210/" + name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with checksum.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(f"{digest}  {path.name}\n")
    print(digest, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    build(parser.parse_args().archive)
