"""Report every first-pass discrepancy without scoring divergent continuations."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile

from cdna2.io import digest, sha
from scripts.mi210.nano_full import ATOL, CASES, PLAN_SHA256, compare, require


def difference(cpu, gpu):
    """Compare scores only for the same token conditioned on the same history."""
    for row in (cpu, gpu):
        require(len(row["tokens"]) == len(row["scores"]) > 0
                and all(math.isfinite(x) for x in row["scores"]), "Invalid evidence")
    errors = []
    for i, (x, y) in enumerate(zip(cpu["tokens"], gpu["tokens"])):
        if x != y:
            break
        errors.append(abs(cpu["scores"][i] - gpu["scores"][i]))
    n = len(errors)
    mismatch = None
    if n != len(cpu["tokens"]) or n != len(gpu["tokens"]):
        def token(row):
            return row["tokens"][n] if n < len(row["tokens"]) else None
        mismatch = dict(position=n+1, cpu=token(cpu), gpu=token(gpu))
    return dict(common_prefix=n, first_token_mismatch=mismatch,
                same_finish=cpu["finish"] == gpu["finish"],
                max_prefix_gap=max(errors, default=None),
                over_limit=[i+1 for i, x in enumerate(errors) if x > ATOL])


def audit(path, expected):
    require(sha(path) == expected, "Changed evidence archive")
    with ZipFile(path) as archive:
        require(len(set(archive.namelist())) == len(archive.namelist()), "Duplicate evidence")
        checks = json.loads(archive.read("checksums.json"))

        def read(name):
            body = archive.read(name)
            require(sha256(body).hexdigest() == checks[name], "Evidence file changed")
            return json.loads(body)

        cpu = read("reference/run/summary.json")
        gpu = read("nano0/run/summary.json")
        require(cpu["status"] == "complete" and not cpu["device_execution"] and gpu["device_execution"]
                and cpu["depth"] == gpu["depth"] == 0
                and cpu["prompts"] == digest(CASES) and cpu["plan"] == PLAN_SHA256
                and gpu["reference"] == checks["reference/run/summary.json"]
                and all(cpu[k] == gpu[k] for k in ("prompts", "plan", "files", "revision")),
                "Unmatched target and reference")
        compare(cpu["cases"], cpu["cases"])
        rows = {k: difference(cpu["cases"][k], read(f"nano0/run/0-{k}.json")) for k in CASES}
        return dict(diagnostic_only=True, status=gpu["status"], tolerance=ATOL, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.sha256), indent=2))
