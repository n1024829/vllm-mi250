"""Locate the first cross-device difference while both token histories agree."""
import argparse
import json
from pathlib import Path

from cdna2.io import digest, read, sha
from scripts.mi210.nano_full import CASES, PLAN_SHA256, require


def locate(expected, actual, baseline, observed):
    require(len(expected) == len(baseline) and len(actual) == len(observed)
            and expected and actual, "Incomplete trace")
    first = {}
    routing = dict(reordered=0, membership_changes=0, first_membership_change=None)
    for step, (cpu, gpu) in enumerate(zip(expected, actual)):
        require(len(cpu) == len(gpu) == 44, "Incomplete target")
        for x, y in zip(cpu, gpu, strict=True):
            require(x.keys() == y.keys() and x["layer"] == y["layer"], "Wrong layer order or metadata")
            for key in x:
                if x[key] == y[key]:
                    continue
                row = dict(decision=step+1, layer=x["layer"])
                if key in ("residual", "routes"):
                    require(len(x[key]) == len(y[key]), "Wrong prefill width")
                    row["input_row"] = next(i for i, (a,b) in enumerate(zip(x[key], y[key])) if a != b)
                if key == "routes":
                    for i,(a,b) in enumerate(zip(x[key], y[key], strict=True)):
                        require(len(set(a)) == len(a) == len(b) == len(set(b)), "Invalid route list")
                        if a == b:
                            continue
                        if set(a) == set(b):
                            routing["reordered"] += 1
                        else:
                            routing["membership_changes"] += 1
                            if routing["first_membership_change"] is None:
                                routing["first_membership_change"] = dict(
                                    decision=step+1,layer=x["layer"],input_row=i,
                                    cpu_only=sorted(set(a)-set(b)),gpu_only=sorted(set(b)-set(a)))
                first.setdefault(key, row)
        # Both executions consumed the same inputs for this decision, even
        # if the chosen tokens differ. The following inputs would diverge.
        if baseline[step] != observed[step]:
            first["token"] = dict(decision=step+1, cpu=baseline[step], gpu=observed[step])
            break
    return dict(compared=step+1, first=first, same_length=len(expected) == len(actual), routing=routing)


def report(local, device):
    a, b = (read(p/"summary.json") for p in (local, device))
    precise = a.get("precise_bf16", False)
    if "runtime" in a:
        require(b.get("serial_projections") is True, "Expected serial GPU projection shapes")
    require(not a.get("stable_cpu") and precise == b.get("precise_bf16", False)
            and a.get("precise_gdp", False) == b.get("precise_gdp", False),
            "Different projection arithmetic")
    require(a["cpu_only"] and a["teacher_forced"] and (precise or not a["first"]["serial"]) and
            a["plan"] == b["plan"] == PLAN_SHA256 and a["reference_cases"] == b["reference_cases"]
            and b["prompts"] == digest(CASES) and b["device_execution"] and b["depth"] == 0 and
            b["trace"] and b["status"] in ("failed", "complete"), "Mismatched trace inputs")
    layers = []
    for i in sorted(map(int, a["traces"])):
        file = local/f"layer-{i:02}.json"
        require(sha(file) == a["traces"][str(i)], "Changed local trace")
        layers.append(read(file))
    results = {}
    for case in CASES:
        path = device/f"trace-{case}.json"
        require(sha(path) == b["traces"][case], "Changed GPU trace")
        actual = read(path)
        expected = list(zip(*(block[case]["trace"] for block in layers), strict=True))
        tokens = b["passes"][0]["results"][case]["tokens"]
        results[case] = locate(expected, [actual[i:i+44] for i in range(0,len(actual),44)],
                               a["tokens"][case], tokens)
    return dict(diagnostic_only=True, cases=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local", type=Path)
    cli.add_argument("device", type=Path)
    args = cli.parse_args()
    print(json.dumps(report(args.local, args.device), indent=2))
