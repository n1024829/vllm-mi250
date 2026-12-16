"""Count full Mini verifier calls in the four passing December application exports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


# Read each named job exactly once. The first two-client attempt failed and
# later archives can contain copies of earlier results.
EXPORTS = {
    (1, 3): ("b0", "0a1f4d899ec221dfd1ff2e730b2db78a67f8f868d7c6db9c6f11016b20153483"),
    (1, 5): ("b2", "1e2a58432f55f87451b391d3684763344f7c0a294f6b416799f370d05f7c310f"),
    (2, 3): ("b2", "9414d11539e4b23060a06b42ac62c6011d64947970ebecdf56a7b5d7da182190"),
    (2, 5): ("b2", "0873605f62ae6f24f001aaadde23198bb224689bffd7ed2ec2218930ab544a56"),
}


def counts(root, clients, repeats):
    attempt, expected = EXPORTS[clients, repeats]
    job = f"native-r{repeats}-c{clients}-graph"
    path = root / attempt / "exports" / (job + ".zip")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Wrong archive for {job}")
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("SHA256SUMS.json"))

        def checked(name):
            blob = archive.read(name)
            if hashlib.sha256(blob).hexdigest() != manifest[name]:
                raise ValueError(f"Unexpected {name} in {job}")
            return json.loads(blob)

        report = checked(job + "/result.json")
        if checked("status.json")[job]["state"] != "pass" or report["source"] != "device":
            raise ValueError("Expected a successful device job")

    groups = 12 * repeats // clients
    pairs = report["pairs"]
    if (not report["graph_only"] or len(report["draft_proofs"]) != 2 or len(pairs) != 2 * groups
            or any(p["mode"] != "decode-graph" or p["concurrency"] != clients for p in pairs)):
        raise ValueError("Unexpected workload geometry")
    totals = Counter()
    for proof in report["draft_proofs"]:
        phases = {k: v for k, v in proof["by_phase"].items() if k.startswith("measured-")}
        if (proof["version"] != 3 or proof["mode"] != "decode-graph"
                or phases.keys() != {f"measured-{i}" for i in range(groups)}
                or sum(c["verified_steps"] for c in phases.values()) != proof["measured_steps"]):
            raise ValueError("Missing verifier phases or steps")
        for c in phases.values():
            if c["max_live_batch"] != clients or c.get("serial", 0) + 2 * c.get("batched", 0) > c["verified_steps"]:
                raise ValueError("Inconsistent live verifier counts")
            totals.update({k: c.get(k, 0) for k in ("serial", "batched", "verified_steps", "accepted",
                                                    "retired_calls", "mixed")})
    for field, key in (("verified_steps", "steps"), ("accepted", "accepted")):
        if totals[field] != sum(p["counters"][key] for p in pairs):
            raise ValueError("Proof and application counters differ")
    return totals


def summary(root, clients):
    data = counts(root, clients, 3)
    data.update(counts(root, clients, 5))
    full = data["serial"] + data["batched"]
    return dict(clients=clients, **data, serial_share=data["serial"] / full,
                other_steps=data["verified_steps"] - data["serial"] - 2 * data["batched"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs/wiline-mi210-20261214T200755Z-native"))
    args = parser.parse_args()
    print(json.dumps([summary(args.root, clients) for clients in (1, 2)], indent=2))
