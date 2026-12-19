"""Desktop evidence review only. Never schedules a server or selects a candidate."""
import argparse
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile
from hashlib import sha256

from cdna2.io import read, sha
from scripts.mini100_study import marks

MANIFEST = "9d855edbd2ed27b23e99eb58796ef5d763d61eb8a8a92bcc3473d33c7d78dc03"
ZIP = "a772a903983b487b3a5509b6917ccd8593168b91f32a682783828ea00c59640d"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(path):
    require(sha(path) == ZIP, "Changed profile release")
    with ZipFile(path) as z:
        sums = z.read("SHA256SUMS")
        require(sha256(sums).hexdigest() == MANIFEST, "Changed manifest")
        return json.loads(z.read("plan.json"))


def review(record, paths):
    jobs = {j["arm"]:j for j in record["schedule"]["profiles"]}
    selected = {}
    for path in paths:
        row = read(path/"summary.json")
        receipt = read(path/"receipt.json")
        require(not (path/"failure.json").exists() and receipt["pairs"] is None
                and receipt["summary"] == sha(path/"summary.json"), "Failed or changed profile")
        arm = row["arm"]
        require(arm in jobs and arm not in selected and row["manifest"] == MANIFEST
                and row["site"] == record["servers"][arm]["site_sha256"]
                and all(row[k] == v for k,v in jobs[arm].items()) and row["status"] == "complete"
                and row["profile"] is True and row["synthetic"] is False and row["grouped"] is False
                and row["sampled"] is False and row["marks"] == marks(arm)
                and 0 < row["peak_hbm_bytes"] <= 64*2**30, "Wrong profile identity")
        require(set(row["work"]) == {"1","4"}, "Missing work")
        for width, fingerprint in row["work"].items():
            profile = row["profiles"][width]
            require(re.fullmatch("[a-f0-9]{64}",fingerprint) and profile["graph_launches"] > 0
                    and row["target_graphs"].get(str(8*int(width)),0) > 0
                    and 0 < profile["busy_us"] < math.inf, "Invalid workload or profile")
        selected[arm] = (row["work"], str(path), receipt["summary"])
    require(set(selected) in ({"bf16","combined"},set(jobs)), "Need the first pair or all five profiles")
    mismatch = {a:[n for n in ("1","4") if work[n] != selected["bf16"][0][n]]
                for a,(work,_,_) in selected.items() if work != selected["bf16"][0]}
    return dict(ready=not mismatch, mismatch=mismatch, summaries={k:v[2] for k,v in selected.items()},
                remaining=[] if mismatch else [j for a,j in jobs.items() if a not in selected],
                shortlist_order=[selected[a][1] for a in jobs] if not mismatch and len(selected)==5 else [],
                execution_authorized=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("profiles", type=Path, nargs="+")
    args = cli.parse_args()
    decision = review(plan(args.archive), args.profiles)
    print(json.dumps(decision, indent=2))
    if not decision["ready"]:
        raise SystemExit(2)
