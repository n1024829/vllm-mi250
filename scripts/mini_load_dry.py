"""Deterministic CPU fixtures for the closed-loop evidence path. No hardware claims."""
import argparse
from collections import Counter
from pathlib import Path
from threading import Event

from cdna2 import dspark_observe as obs
from cdna2.io import digest, read, save, save_rows
from cdna2.mini_frames import MODEL, TEXT, END, EOS
from scripts import dspark_pair, mini_load as load
from scripts.dspark_pair import require
from scripts.mini_load_device import reduce_phase
from scripts.mini_study import INPUTS
from scripts.mini_study_driver import replay_counts


def fixture(directory, items, spec, depth, *, batch_policy=None):
    """Replay mixed prefill/decode, out-of-order finishes and slot recycling."""
    n = spec["clients"]
    directory.mkdir(parents=True)
    start, phase = "fixture", "measured-0"
    obs.arm_native(directory, start)
    marker = dspark_pair.marker(start, phase)
    schedule, workers, calls = [], [], []
    before = dict.fromkeys(["steps", "accepted", "verified", "proposed", "decode_count", "prefill_count",
                            "prefill_sum", "decode_sum", *(f"pos{i}" for i in range(depth))], 0)
    after = Counter(before)
    results = []
    for i, item in enumerate(items):
        fixed = spec["kind"] != "application"
        count = item["max_tokens"] if fixed else 17+i%4
        ids = [MODEL, TEXT]+[9]*(count-4)+[END, EOS]
        results.append(dict(prompt_token_ids=item["input_ids"], output_token_ids=ids, completion_tokens=count,
                            prompt_tokens=len(item["input_ids"]), timeline=[], first_event_tokens=1,
                            finish="length" if fixed else "stop", done=True))
    pending = [r["prompt_tokens"] for r in results]
    positions = [0]*len(items)
    active = {}
    budgets = {}
    waiting = iter(range(len(items)))
    for step in range(10000):
        for slot in range(n):
            if slot not in active and (i := next(waiting, None)) is not None:
                active[slot] = i
                results[i]["start"] = step+.01
        if not active:
            break
        scheduled, returned, flags = [], [], []
        budget = 512
        for slot, i in sorted(active.items(), key=lambda kv: bool(pending[kv[1]])):
            if not budget:
                break
            result = results[i]
            prefill = pending[i] > 0
            incoming = 0 if prefill else budgets[i]
            width = min(pending[i], budget) if prefill else incoming+1
            budget -= width
            before_pos = positions[i]
            owner = digest([start, i])
            admitted = pending[i] == result["prompt_tokens"]
            entry = dict(slot=slot, owner_sha256=owner, incoming=incoming, width=width,
                         admitted=admitted, computed=result["prompt_tokens"]-pending[i]+max(0, before_pos-1))
            if admitted:
                entry["prompt_sha256"] = digest(result["prompt_token_ids"])
            scheduled.append(entry)
            flags.append(prefill)
            if prefill:
                pending[i] -= width
                emitted = int(not pending[i])
            else:
                emitted = min(2+i%(incoming-1), result["completion_tokens"]-before_pos)
                after.update(steps=1, proposed=incoming, verified=incoming, accepted=emitted-1)
                after.update(f"pos{pos}" for pos in range(emitted-1))
            positions[i] += emitted
            finished = positions[i] == result["completion_tokens"]
            if emitted:
                result["timeline"].append((step+.5, emitted))
            if finished:
                del active[slot]
                result.update(first=result["timeline"][0][0], last=step+.5, end=step+.75,
                              events=len(result["timeline"]))
            returned.append(dict(owner_sha256=owner, retired=False, finish=result["finish"] if finished else None,
                                 output_tokens=positions[i], sampled=emitted, proposed=incoming, verified=incoming,
                                 emitted_sha256=digest(result["output_token_ids"][before_pos:positions[i]])))
        common = dict(start_sha256=digest(start), phase=phase, seq=step)
        widths = [s["width"] for s in scheduled]
        configured = depth
        if batch_policy is not None:
            configured, = [k for lo, hi, k in batch_policy if lo <= len(scheduled) <= hi]
        k = 0 if all(flags) and not any(s["sampled"] for s in returned) else configured
        for entry in scheduled:
            if entry["slot"] in active:
                budgets[active[entry["slot"]]] = k
        schedule.extend([dict(common, returned=False, slots=scheduled, preempted=False, skip_drafts=k == 0,
                              configured_steps=configured), dict(common, returned=True, slots=returned)])
        mode = ("eager" if all(flags) else "decode-graph") if k else None
        workers.append(dict(common, execution=mode, slots=scheduled, requested_steps=k,
                            storage=[] if k else [[0, sum(widths)]], generations=int(mode == "eager"),
                            replays=int(not all(flags)), graph_reqs=0 if all(flags) else len(flags)))
        calls.append(dict(marker, seq=step, execution=mode, speculator="MiniDSparkSpeculator",
                          query_width=depth+1, requested_steps=k, num_reqs=len(flags), scheduled=widths,
                          width=sum(widths), padded=sum(widths), is_prefilling=flags, has_prefill=any(flags),
                          draft_tokens=sum(s["incoming"] for s in scheduled), decode_graph_eligible=not any(flags)))
    require(not active, "Synthetic workload stalled")
    for kind in ("prefill", "decode"):
        after[kind+"_count"] = len(items)
        after[kind+"_sum"] = float(len(items))
    for name, data in ((obs.SCHEDULE, schedule), (obs.WORKER, workers), ("draft-calls.jsonl", calls)):
        save_rows(directory/name, data)
    return directory, phase, items, results, before, after, spec, depth


def rehearse(inputs, out):
    require(digest(inputs) == INPUTS, "Different private inputs")
    out.mkdir(parents=True)
    # Exercise the actual threaded queue as well as deterministic virtual time.
    for clients in load.LOADS:
        prompts = load.workloads(inputs, "fixed", clients)
        for grouped in (True, False):
            replacement = Event()
            finished = set()

            def reply(item, index):
                require(item is prompts[index], "Queue index changed")
                if grouped:
                    require(set(range(index//clients*clients)) <= finished, "Group barrier failed")
                elif clients > 1:
                    if index == clients:
                        replacement.set()
                    if index == 0:
                        require(replacement.wait(5), "No refill while first request active")
                finished.add(index)
                return index+1

            require(load.pump(prompts, clients, reply, grouped=grouped) == list(range(1, 17)),
                    "Missing queue result")
    checks = []
    for depth in (7, 4):
        for spec in load.matrix("bf16", 0)[:6] + (load.matrix("prefill", 0)[:5] if depth == 7 else []):
            items = load.workloads(inputs, spec["kind"], spec["clients"], length=spec["length"])
            path = out/f"case-{len(checks):02}"
            args = fixture(path, items, spec, depth)
            result = reduce_phase(*args)
            counts = result["metrics"]["graphs"]
            replay_counts("\n".join(f"| {w} | {w} | 0 | FULL | {n} |" for w, n in counts.items()),
                          [result["proof"]])
            checks.append(dict(spec=spec, depth=depth, requests=len(items)))
    save(out/"rehearsal.json", dict(synthetic=True, device_execution=False, queue_checks=6, cases=checks))
    return len(checks)


if __name__ == "__main__":
    from scripts.mini_load_package import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.manifest)
    print(rehearse(read(args.inputs), args.out), "synthetic load checks passed")
