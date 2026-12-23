"""Build both M2.25 kits from pinned Git objects. No GPU access or downloads."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
COMMITS = {
    "layout": "83e5db97d0331c3ec211d9659305c30dbe423d77",
    "single": "a9fbd8203a8fe212420f03f57cf8de3de2c9bbc1",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(label, commit, model, bundle, source):
    archive = source / "tree.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", archive, commit], cwd=ROOT, check=True)
    with ZipFile(archive) as z:
        z.extractall(source)
    helper = (source / "scripts/mi210_nano_petit.py").read_bytes()
    probe = bundle / "mi210_nano_petit.py"
    if probe.exists() and probe.read_bytes() != helper:
        raise ValueError("Different full-block harnesses")
    probe.write_bytes(helper)
    env = dict(
        os.environ,
        PYTHONPATH=str(source / "src"),
        VLLM_TARGET_DEVICE="cpu",
        VLLM_CDNA2_ENABLE="0",
        UV_OFFLINE="1",
        SOURCE_DATE_EPOCH="1797897600",
    )
    subprocess.run(["uv", "build", "--wheel", "--quiet"], cwd=source, env=env, check=True)
    (wheel,) = (source / "dist").glob("*.whl")
    fixtures = ROOT / "tests/fixtures/nano-4k"
    kit = bundle / label
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "vllm_cdna2.models.mistral5_nano.run_4k",
            "prepare",
            model,
            kit,
            fixtures / "nano-plan.json",
            fixtures / "original.json",
            fixtures / "reference.json",
            wheel,
            ROOT / "docs/research/2026-12-19-mi210-records/nano.json",
        ],
        env=env,
        cwd=source,
        check=True,
    )
    path = kit / "manifest.json"
    manifest = json.loads(path.read_bytes())
    historical = manifest["historical_digests"]
    if len(historical) != 4 or not all(historical.values()):
        raise ValueError("Historical digest mismatch")
    return dict(commit=commit, manifest=checksum(path), wheel=checksum(wheel))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle = args.output.resolve()
    bundle.mkdir(parents=True, exist_ok=False)
    kits = {}
    for label, commit in COMMITS.items():
        with tempfile.TemporaryDirectory() as folder:
            kits[label] = build(label, commit, args.model.resolve(), bundle, Path(folder))
    path = bundle / "bundle.json"
    path.write_text(
        json.dumps(dict(kits=kits, probe=checksum(bundle / "mi210_nano_petit.py")), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Bundle SHA256", checksum(path))


if __name__ == "__main__":
    main()
