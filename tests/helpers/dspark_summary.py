"""Audit private CPU receipts. Report zero-based mismatch locations without token IDs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from cdna2.io import read, save, sha
from cdna2.mini_frames import CALL, TEXT, THINK


def mismatch(a, b):
    return next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]),
                None if len(a) == len(b) else min(len(a), len(b)))


def audit(path, greedy, manifest_hash, category):
    if not path.exists():
        return dict(status="missing")
    row = read(path)
    if row["manifest_sha256"] != manifest_hash or row["category"] != category:
        raise ValueError("Changed manifest or category")
    if row["status"] in ("error", "too_long"):
        return dict(status=row["status"], input_tokens=len(row["input_ids"]))
    decode = row["decode"]
    committed = decode["generated"]
    eos = row["eos"]
    if not committed or eos in committed[:-1] or (committed[-1] == eos) != (decode["finish"] == "eos"):
        raise ValueError("Invalid stopping point")
    offsets = {"draft": None, "rejection": None}
    lengths = []
    rebuilt = committed[:1]
    for index, step in enumerate(decode["steps"]):
        n = step["accepted"]
        draft, comparison = step["draft"], step["comparison"]
        diff = mismatch(draft, comparison["reference"])
        if (len(draft) != 7 or len(comparison["reference"]) != 7 or not 0 <= n <= 7
                or comparison["match"] != (diff is None) or step["anchor"] != rebuilt[-1]
                or step["prefix"] != len(row["input_ids"]) + len(rebuilt) - 1):
            raise ValueError("Invalid proposal or anchor")
        if diff is not None and offsets["draft"] is None:
            offsets["draft"] = [index, diff]
        lengths.append(n)
        rebuilt.extend(draft[:n])
        if step["next_anchor"] is not None:
            if n < 7:
                if step["rejection"] != dict(position=n, observed=draft[n], expected=step["next_anchor"]):
                    raise ValueError("Invalid rejection evidence")
                if offsets["rejection"] is None:
                    offsets["rejection"] = [index, n]
            rebuilt.append(step["next_anchor"])
        elif rebuilt[-1] != eos:
            raise ValueError("Missing correction or bonus")
    if rebuilt != committed or sum(lengths) != decode["accepted"] or len(lengths)*7 != decode["proposed"]:
        raise ValueError("Inconsistent commit count")
    offsets["teacher"] = mismatch(committed, decode["greedy"])
    verified = greedy.exists()
    if verified:
        fresh = read(greedy)
        offsets["greedy"] = mismatch(committed, fresh["greedy"])
        if (fresh["comparison_sha256"] != sha(path) or fresh["committed"] != committed
                or fresh["input_ids"] != row["input_ids"] or fresh["parity"] != (offsets["greedy"] is None)):
            raise ValueError("Unbound greedy replay")
    return dict(status=decode["finish"], input_tokens=len(row["input_ids"]), tokens=len(committed),
                lengths=lengths, replayed=verified, first=offsets, thinking=THINK in committed,
                text=TEXT in committed, call=CALL in committed, **acceptance(lengths))


def acceptance(lengths):
    steps = len(lengths)
    counts = [sum(n > i for n in lengths) for i in range(7)]
    return dict(steps=steps, proposed=steps*7, accepted=sum(lengths), accepted_by_position=counts,
                zero_steps=lengths.count(0), accepted_per_step=sum(lengths)/steps if steps else None,
                fraction_by_position=[x/steps for x in counts] if steps else None)


def pool(cases):
    lengths = [n for r in cases.values() for n in r.get("lengths", [])]
    first = {}
    for key in ("draft", "rejection", "teacher", "greedy"):
        first[key] = next(([name, item["first"][key]] for name, item in cases.items()
                          if item.get("first", {}).get(key) is not None), None)
    return dict(coverage=dict(Counter(r["status"] for r in cases.values())),
                replayed=sum(bool(r.get("replayed")) for r in cases.values()),
                tokens=sum(r.get("tokens", 0) for r in cases.values()),
                replayed_tokens=sum(r.get("tokens", 0) for r in cases.values() if r.get("replayed")),
                first=first, **acceptance(lengths))


def summarize(manifest, study, greedy):
    groups, cases = defaultdict(dict), {}
    fingerprint = sha(manifest)
    for row in read(manifest):
        if not row.get("held_out"):
            name, category = row["name"], row["category"]
            filename = name + ".json"
            item = audit(study / filename, greedy / filename, fingerprint, category)
            cases[name] = groups[category][name] = dict(category=category, **item)
    return dict(diagnostic=True, manifest_sha256=fingerprint, cases=cases, total=pool(cases),
                categories={key: pool(group) for key, group in groups.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "study", "greedy", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Select a fresh summary")
    report = summarize(args.manifest, args.study, args.greedy)
    save(args.output, report)
    print(report["total"])
