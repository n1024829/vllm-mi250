"""Verify the private single-boot delivery and print its job order. Offline only."""
import hashlib
import json
from zipfile import ZipFile

from cdna2.io import read, sha
from cdna2.models import ROOT
from scripts.mi210 import graph_next, same_boot

PREP = "runs/mi210-combined"
INDEX = "af57471d1c146e52be9493cb16f303a0026f3c6ead45d2dad6fb9bb9ae2716e5"


def queue(root=ROOT):
    baseline = graph_next.queue(root)
    plan = same_boot.combined(baseline)
    directory = root/PREP/"ready"
    index = directory.with_name("ready-sha256.json")
    if sha(index) != INDEX:
        raise ValueError("Changed combined launcher index")
    files = read(index)
    for name, expected in files.items():
        path = directory/name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError(f"Changed combined launcher file {name}")
    if (root/"scripts/mi210/same_boot.py").read_text() != (directory/"same_boot.py").read_text():
        raise ValueError("Combined supervisor source drift")
    original = read(root/baseline["launcher"]/"sealed.json")["files"]
    members = dict(original, **{k: files[k] for k in ("supervise.py", "protect.py", "same_boot.py")})
    members["wave.zip"] = plan["packages"]["wave64"]["sha256"]
    if read(directory/"sealed.json") != dict(payload=files["payload.zip"], files=members):
        raise ValueError("Incorrect combined deployment")
    with ZipFile(directory/"payload.zip") as z:
        if sorted(z.namelist()) != sorted(members) or any(
                hashlib.sha256(z.read(k)).hexdigest() != v for k, v in members.items()):
            raise ValueError("Changed combined payload")
    return dict(plan, launcher=directory.relative_to(root).as_posix(), payload_sha256=files["payload.zip"])


if __name__ == "__main__":
    print(json.dumps(queue(), indent=2))
