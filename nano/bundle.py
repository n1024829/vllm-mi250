"""Assemble a local probe with the verified plugin wheel and the project's CDNA2 sources."""
import argparse
import shutil
import zipfile
from pathlib import Path

from cdna2.io import read, sha
from cdna2_nano.layout import hf_config

HERE = Path(__file__).resolve().parent


def bundle(directory, wheel, contexts, report, config):
    if (directory.with_suffix(".zip").exists() or directory.exists()
            or wheel.name != "cdna2_nano_experimental-0.1.0-py3-none-any.whl"):
        raise ValueError("Use a fresh directory and the experimental wheel")
    if read(config) != hf_config():
        raise ValueError("Config drift")
    r = read(report)
    if (r["mode"] != "interpret" or r["script"] != sha(HERE/"offline.py")
            or r["kernels"] != sha(HERE/"cdna2_nano/ops.py") or len(r["cases"]) != 17):
        raise ValueError("Stale or incomplete interpreter report")
    fixtures = [contexts/f for f in ("target.npz", "draft.npz")]
    projections = [row for row in r["cases"] if "fixture" in row]
    if [sha(x) for x in fixtures] != [row["fixture"] for row in projections]:
        raise ValueError("Unverified fixtures")
    if any(row.get("selected") != 2048 or not all(
            isinstance(row.get(mode), dict) and "maximum_error" in row[mode]
            for mode in ("scalar", "mfma")) for row in projections):
        raise ValueError("Both Nano index paths need projected fixtures")
    directory.mkdir(parents=True)
    site = directory/"site"
    with zipfile.ZipFile(wheel) as z:
        package = {f"cdna2_nano/{p.name}": p for p in (HERE/"cdna2_nano").glob("*.py")}
        for name, src in package.items():
            if src.read_bytes() != z.read(name):
                raise ValueError(f"Stale {name}")
        metadata = "cdna2_nano_experimental-0.1.0.dist-info/"
        for name in z.namelist():
            if name not in package and (not name.startswith(metadata) or "/" in name[len(metadata):]
                                        or "\\" in name):
                raise ValueError(f"Unexpected wheel content {name}")
        if b"cdna2_nano = cdna2_nano:register" not in z.read(metadata+"entry_points.txt"):
            raise ValueError("Wrong plugin")
        z.extractall(site)
    root = HERE.parent/"cdna2"
    for path in [*root.rglob("*.py"), *root.glob("data/*.json")]:
        out = site/"cdna2"/path.relative_to(root)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
    (directory/"config").mkdir()
    shutil.copyfile(config, directory/"config/config.json")
    for file in (*fixtures, HERE/"probe.py", HERE/"upstream.lock.json", *HERE.parent.glob("licenses/*.txt")):
        shutil.copyfile(file, directory/file.name)
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    sums = "".join(f"{sha(p)}  {p.relative_to(directory).as_posix()}\n" for p in files)
    (directory/"SHA256SUMS").write_bytes(sums.encode())
    archive = directory.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*files, directory/"SHA256SUMS"]:
            z.write(p, p.relative_to(directory.parent).as_posix())
    print(archive, sha(archive))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "wheel", "contexts", "report", "config"):
        cli.add_argument(key, type=Path)
    bundle(**vars(cli.parse_args()))
