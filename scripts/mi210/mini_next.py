"""Verify both local releases and print the next supervised MI210 queue. Offline only."""
import hashlib
import json
from zipfile import ZipFile

from cdna2.io import digest, read, sha
from cdna2.models import ROOT


RELEASES = {
    "cache1": (
        "runs/mini-256k-prep-1218/cache1/release/mini-study.zip",
        "757d21a9615c77b154faff33f966b049d2564aec161a081b459637ee6a106d96",
        "7fd85f801a0b4bf4cd57afc36861b90fceafcff7f1021b3c1ff30bc80283a22d",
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


def sequence(cache, router):
    policy = cache["policy"]
    reserve = policy["shutdown_reserve_s"]
    if (cache["mixed"] or reserve != router["reserve_s"] or reserve != 75*60
            or set(router["servers"]) != set(ARMS) or policy["input_sha256"] != router["inputs"]
            or any(cache[k] != router[k] for k in ("target", "draft", "runtime"))):
        raise ValueError("Incompatible packages")
    limits = policy["deadlines_s"]
    steps = []

    def add(package, job, seconds, **options):
        steps.append(dict(package=package, job=job, limit_s=seconds,
                          minimum_remaining_s=seconds+reserve, **options))

    for mode in ("boundary", "headroom", "long-headroom"):
        add("cache1", mode, limits["long" if mode == "long-headroom" else "screen"])
    add("wave64", "micro", router["micro_s"], review_before="close-256k")
    for order, arms in enumerate((ARMS, ARMS[::-1])):
        for i, arm in enumerate(arms):
            add("wave64", f"{arm}-{order}", router["launch_s"], arm=arm, order=order,
                report_after=i == len(arms)-1)
    return dict(execution_authorized=False, shutdown_reserve_s=reserve, steps=steps,
                total_limit_s=sum(step["limit_s"] for step in steps)+reserve)


def queue(root=ROOT):
    cache, router = (checked(root, name) for name in ("cache1", "wave64"))
    if digest(read(root/INPUTS)) != router["inputs"]:
        raise ValueError("Wrong private Mini inputs")
    packages = {k: dict(path=p, sha256=a, manifest=m, plan=h) for k, (p, a, m, h) in RELEASES.items()}
    return dict(sequence(cache, router), packages=packages, instructions="prompts/mi210-next.md")


if __name__ == "__main__":
    print(json.dumps(queue(), indent=2))
