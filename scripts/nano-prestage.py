"""Read-only inventory of a Nano session kit and existing checkpoint caches. Never pulls or runs images."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

if Path(__file__).with_name("session.py").is_file():
    # In the checked, extracted session bundle. No project install needed on the host.
    from session import require, verify_kit
else:
    from vllm_cdna2.models.mistral5_nano.session import require, verify_kit


def inventory(directory, entries, full):
    rows = {}
    for name, spec in entries.items():
        path = directory / name
        require(
            path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory.resolve()),
            f"Missing or linked checkpoint file: {name}",
        )
        size = path.stat().st_size
        require(size == spec.get("size", size), f"Size mismatch: {name}")
        row = {"bytes": size}
        if full or not name.endswith(".safetensors"):
            with path.open("rb") as handle:
                value = hashlib.file_digest(handle, "sha256").hexdigest()
            if spec.get("sha256"):
                require(value == spec["sha256"], f"Digest mismatch: {name}")
            else:
                blob = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
                require(blob == spec["git_blob"], f"Git blob mismatch: {name}")
            row["sha256"] = value
        rows[name] = row
    return rows


def inspect_image(image):
    output = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{json .}}", image], timeout=30
    )
    record = json.loads(output)
    require(
        record["Os"] == "linux"
        and record["Architecture"] == "amd64"
        and image.removeprefix("docker.io/") in {s.removeprefix("docker.io/") for s in record["RepoDigests"]},
        "Wrong Docker platform or repository digest",
    )
    return record["Id"]


def check(nano, mini, kit, checksum, evidence=None):
    manifest = verify_kit(kit, checksum)
    with ZipFile(kit / manifest["wheel"]) as wheel:
        models = json.loads(wheel.read("vllm_cdna2/data/models.lock.json"))["models"]
        image = json.loads(wheel.read("vllm_cdna2/data/runtime.lock.json"))["stock_image"]
    require(image == manifest["runtime"], "Runtime mismatch")
    plan = json.loads((kit / "nano-plan.json").read_bytes())
    files = {**plan["files"], "config.json": {"sha256": plan["config_sha256"]}}
    require({p.name for p in nano.iterdir()} == files.keys(), "Unexpected Nano checkpoint layout")
    (target,) = (item for item in models if item["id"] == "thinkingmachines/Inkling-2-Mini")
    entries = {
        row["name"]: row
        for row in target["files"]
        if not row["name"].startswith(".")
        and row["name"] != "mtp.safetensors"
        and not row["name"].endswith((".md", ".png", ".jpg"))
    }
    full = evidence is None
    report = dict(
        manifest=checksum,
        image=image,
        full_weight_hashes=full,
        nano_revision=plan["revision"],
        mini_revision=target["revision"],
        nano=inventory(nano, files, full),
        mini=inventory(mini, entries, full),
    )
    if evidence is not None:
        require(evidence.is_dir(), "Missing evidence directory")
        report["image_id"] = inspect_image(image)
        report["free_bytes"] = shutil.disk_usage(evidence).free
        require(report["free_bytes"] >= plan["evidence_cap_bytes"], "Insufficient space for evidence")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("nano", "mini", "kit"):
        parser.add_argument(key, type=Path)
    parser.add_argument("checksum")
    parser.add_argument(
        "--host",
        type=Path,
        metavar="EVIDENCE",
        help="Fast size and metadata check plus local Docker digest and free space. "
        "The session still hashes all weights before inference.",
    )
    args = parser.parse_args()
    print(json.dumps(check(args.nano, args.mini, args.kit, args.checksum, args.host), indent=2))


if __name__ == "__main__":
    main()
