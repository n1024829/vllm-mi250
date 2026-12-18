"""Verify both local releases and print the next supervised MI210 queue. Offline only."""
import hashlib
import json
from zipfile import ZipFile

from cdna2.io import digest, read, sha
from cdna2.models import ROOT


RELEASES = {
    "drafttail1": (
        "runs/mini-256k-prep-1218/drafttail1/release/mini-study.zip",
        "4c8197007c9642f4238e7913dd7ca40fc0712b81debf3b518e9fe04f822c220b",
        "c157470bedbc98f55a0d73560725e069f3097bcffdde180280c3f2be343bc2fe",
        "6c064aef2ce3f2e8b6df2268b4d398a10707e974faba1cefd09d5b53c80b24a3",
    ),
    "wave64": (
        "runs/wave64/release/mini-wave64.zip",
        "463b116e45cba2c4b5397f3860f0ddf614825013db128ca3b57558088661c81d",
        "2d7ed49fa044028687b7f3e0f61749d3026bc5188bf027f7637f3e9459693f42",
        "02df88725679e4bcbc06927112ad5d0fae560eeab06e10ed67518bb179c5b883",
    ),
}
INPUTS = "runs/cpu18/inputs.private.json"
PREP = "runs/mini-cache-prep-1218"
LAUNCHER_SHA256 = "56d87431549b3065a93ab50571dc3e36b5eb969286bc1ed511ce5dbbbbbe6e5d"
ARMS = ("bf16", "argmax", "packed")


def checked(root, package):
    name, archive, manifest, identity = RELEASES[package]
    path = root/name
    if sha(path) != archive:
        raise ValueError(f"Changed {package} archive")
    with ZipFile(path) as z:
        sums = z.read("SHA256SUMS")
        if hashlib.sha256(sums).hexdigest() != manifest:
            raise ValueError(f"Changed {package} manifest")
        members = [line.split("  ", 1) for line in sums.decode().splitlines()]
        names = {key for _, key in members}
        if len(names) != len(members) or sorted(z.namelist()) != sorted(names | {"SHA256SUMS"}):
            raise ValueError(f"Unexpected {package} files")
        for expected, key in members:
            if hashlib.sha256(z.read(key)).hexdigest() != expected:
                raise ValueError(f"Changed {package} file {key}")
        plan = json.loads(z.read("plan.json"))
    if digest(plan) != identity or plan["execution_authorized"] is not False:
        raise ValueError(f"Unexpected {package} plan")
    return plan


def checked_launcher(root, study_sha256):
    """Bind the private launcher and its actual upload to the reviewed local files."""
    index = root/PREP/"launcher-sha256.json"
    if sha(index) != LAUNCHER_SHA256:
        raise ValueError("Changed launcher index")
    ready = index.parent/"ready"
    files = read(index)
    for name, expected in files.items():
        if sha(ready/name) != expected:
            raise ValueError(f"Changed launcher file {name}")
    with ZipFile(ready/"payload.zip") as z:
        if (hashlib.sha256(z.read("mini.zip")).hexdigest() != study_sha256
                or z.read("inputs.private.json") != (root/INPUTS).read_bytes()):
            raise ValueError("Wrong Mini deployment")
    return files["payload.zip"]


def sequence(cache, router):
    policy = cache["policy"]
    reserve = policy["shutdown_reserve_s"]
    if (cache["mixed"] or reserve != router["reserve_s"] or reserve != 75*60
            or set(router["servers"]) != set(ARMS) or policy["input_sha256"] != router["inputs"]
            or any(cache[k] != router[k] for k in ("target", "draft", "runtime"))):
        raise ValueError("Incompatible packages")
    # The sealed supervisor admits exactly one long run within a 330-minute boot.
    if policy["deadlines_s"]["long"] != 165*60:
        raise ValueError("Diagnostic deadline differs from launcher")

    def step(package, job, seconds, **options):
        return dict(package=package, job=job, limit_s=seconds,
                    minimum_remaining_s=seconds+reserve, **options)

    diagnostic = step("drafttail1", "long-headroom", policy["deadlines_s"]["long"])
    steps = [step("wave64", "micro", router["micro_s"], review_before="close-256k")]
    for order, arms in enumerate((ARMS, ARMS[::-1])):
        for i, arm in enumerate(arms):
            steps.append(step("wave64", f"{arm}-{order}", router["launch_s"], arm=arm,
                              order=order, report_after=i == len(arms)-1))
    followup = dict(execution_authorized=False, steps=steps, shutdown_reserve_s=reserve,
                    minimum_session_s=sum(step["limit_s"] for step in steps)+reserve)
    return dict(execution_authorized=False, shutdown_reserve_s=reserve, steps=[diagnostic],
                startup_limit_s=90*60, total_limit_s=330*60, followup=followup)


def queue(root=ROOT):
    cache, router = (checked(root, name) for name in ("drafttail1", "wave64"))
    if digest(read(root/INPUTS)) != router["inputs"]:
        raise ValueError("Wrong private Mini inputs")
    packages = {k: dict(path=p, sha256=a, manifest=m, plan=h) for k, (p, a, m, h) in RELEASES.items()}
    payload = checked_launcher(root, packages["drafttail1"]["sha256"])
    return dict(sequence(cache, router), packages=packages, payload_sha256=payload,
                instructions="prompts/mi210-next.md")


if __name__ == "__main__":
    print(json.dumps(queue(), indent=2))
