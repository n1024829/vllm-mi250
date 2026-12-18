"""Check the graph-instrumented derivative of the single MI210 job. Offline only."""
import hashlib
import json
from zipfile import ZipFile

from cdna2.io import read, sha
from cdna2.models import ROOT
from scripts.mi210 import graph_memory, mini_next

PREP = "runs/mi210-graph"
INDEX = "d604cd355cf3fc4785590e9c43ebb23a28699dcb95b510f6e09c539693144202"


def queue(root=ROOT):
    original = mini_next.queue(root)
    directory = root/PREP/"candidate"
    index = directory.with_name("candidate-sha256.json")
    if sha(index) != INDEX:
        raise ValueError("Changed graph launcher index")
    files = read(index)
    for name, expected in files.items():
        if sha(directory/name) != expected:
            raise ValueError(f"Changed graph launcher file {name}")
    if (root/"scripts/mi210/graph_memory.py").read_text() != (directory/"graph_memory.py").read_text():
        raise ValueError("Probe source drift")
    seal = read(directory/"sealed.json")
    members = {name: files[name] for name in ("evidence.py", "protect.py", "supervise.py", "graph_memory.py")}
    members.update({"mini.zip": original["packages"]["drafttail1"]["sha256"],
                    "inputs.private.json": sha(root/mini_next.INPUTS)})
    if seal != dict(payload=files["payload.zip"], files=members):
        raise ValueError("Wrong graph deployment")
    with ZipFile(directory/"payload.zip") as archive:
        if sorted(archive.namelist()) != sorted(members) or any(
                hashlib.sha256(archive.read(name)).hexdigest() != value for name, value in members.items()):
            raise ValueError("Graph payload mismatch")
    probes = dict(after="long-headroom success", within_job_budget=True, inference_requests=0,
                  per_start_limit_s=graph_memory.START_SECONDS, cleanup_margin_s=90,
                  cases=[dict(name=name, slots=slots, capture_requests=list(sizes), dspark=draft)
                         for name, (slots, sizes, draft) in graph_memory.CASES.items()])
    return dict(original, launcher=directory.relative_to(root).as_posix(),
                payload_sha256=seal["payload"], graph_memory=probes)


if __name__ == "__main__":
    print(json.dumps(queue(), indent=2))
