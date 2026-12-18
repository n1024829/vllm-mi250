"""Local, read-only triage of Mini v3 receipts. No timing or admission decisions."""
import argparse
import re
from pathlib import Path

from cdna2 import dspark_observe as obs
from cdna2.io import canonical, digest, read, rows
from scripts.dspark_pair import kind_of, require


def failures(directory, phase, window):
    """Join by phase order. Startup calls can offset the two independent sequences."""
    require(re.fullmatch(r"measured-[0-9]{1,2}", phase) and window in (4096, 4112, 262912, 262928),
            "Unexpected phase or window")
    marker = read(directory/obs.MARKER)
    require(marker["version"] == 3, "Expected native receipts")
    start = marker["start_id"]
    def selected(file):
        return [r for r in rows(directory/file) if r["phase"] == phase]
    events = selected(obs.SCHEDULE)
    issued = [r for r in events if not r["returned"]]
    returned = [r for r in events if r["returned"]]
    calls, workers = selected("draft-calls.jsonl"), selected(obs.WORKER)
    for stream in (issued, returned, calls, workers):
        require(stream and [r["seq"] for r in stream] ==
                list(range(stream[0]["seq"], stream[0]["seq"]+len(issued))), "Trace gap or duplicate")
    require(all(r["start_sha256"] == digest(start) for r in events+workers), "Stale receipt")
    for issue, ret, call, worker in zip(issued, returned, calls, workers, strict=True):
        require(issue["seq"] == ret["seq"] and call["seq"] == worker["seq"]
                and call["start_id"] == start, "Misaligned receipts")
        try:
            kind_of(call, "decode-graph")
        except ValueError:
            pass
        else:
            continue
        index = next((i for i, n in enumerate(call["scheduled"]) if n != 8), 0)
        lane = worker["slots"][index]
        def match(row):
            slot, = [s for s in row["slots"] if s["owner_sha256"] == lane["owner_sha256"]]
            return slot
        req, result = match(issue), match(ret)
        require(req["width"] == lane["width"] == call["scheduled"][index]
                and req["incoming"] == lane["incoming"]
                and worker["requested_steps"] == call["requested_steps"], "Conflicting observations")
        pos = req["computed"]
        remaining = None
        if "max_tokens" in req:
            remaining = req["max_tokens"] - req["output_tokens"]
        # These are host counters. No per-call successful target replay was
        # recorded by the r2 observer. Do not infer it from draft execution.
        fields = dict(sequence=issue["seq"], call_sequence=call["seq"], slot=lane["slot"],
                      computed=pos, worker_computed=lane["computed"], space_after_reserve=window-pos-1,
                      remaining=remaining, placeholders=req.get("placeholders"),
                      pending_steps=req.get("pending_steps"), scheduled=req["width"],
                      incoming=req["incoming"], requested=call["requested_steps"],
                      raw=call["width"], padded=call["padded"], draft_replays=worker["replays"],
                      graph_requests=worker["graph_reqs"],
                      target_replays=worker.get("target", {}).get("replays") if window == 262928 else None,
                      sampled=result.get("sampled"), output_after=result.get("output_tokens"))
        require(all(v is None or (type(v) is int and 0 <= v <= 2**31-1) for v in fields.values()),
                "Invalid trace scalar")
        yield dict(phase=phase, synthetic=(directory/"synthetic.json").is_file(),
                   admitted=False, preempted=bool(issue["preempted"]), **fields)


def inspect_phase(directory, phase, window):
    record = next(failures(directory, phase, window), None)
    require(record is not None, "No classification failure in requested phase")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--phase", default="measured-7")
    parser.add_argument("--window", type=int, default=262912)
    parser.add_argument("--all-failures", action="store_true", help="Review in order locally on the guest")
    args = parser.parse_args()
    if args.all_failures:
        records = list(failures(args.directory, args.phase, args.window))
        require(records, "No classification failure in requested phase")
        print(canonical(records))
    else:
        print(canonical(inspect_phase(args.directory, args.phase, args.window)))
