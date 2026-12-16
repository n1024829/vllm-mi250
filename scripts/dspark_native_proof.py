"""Replay private DSpark observations for the variable-length, cache-off study.

The fixed comparison has a separate marker and verifier. Native requests can
arrive in any order within a cohort, finish on EOS, or accept no proposals.
Every admission and emitted slice must still match a specific client stream.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby

from cdna2 import dspark_proof as fixed, spec_bench
from cdna2.mini_width import width
from cdna2.io import canonical, digest, read, rows, sha
from scripts import dspark_pair as pair


@dataclass(frozen=True)
class _Stream:
    prompt_sha256: str
    prompt: int
    cap: int
    ids: list[int]
    finish: str
    group: int


def _streams(directory, plan, groups, evidence):
    # The recovery probes use ignore_eos and a fixed order in both arms.
    a, b, suffix = spec_bench.checked_recovery(directory)
    pending = {"recovery": []}
    for (prompt, ids), (length, cap, group) in zip(
            (a, b, a, b, b, a, a, suffix), fixed.RECOVERY, strict=True):
        pair.require((len(prompt), len(ids)) == (length, cap), "Changed recovery geometry")
        pending["recovery"].append(_Stream(digest(prompt), length, cap, ids, "length", group))
    for index, (phase, group, batch) in enumerate(zip(pair.phases(groups), groups, evidence, strict=True)):
        fixed._match(batch, "Wrong native phase or cases", phase=phase, cases=group)
        pending[phase] = []
        for key, row in zip(group, batch["streams"], strict=True):
            item = plan["cases"][key]
            pair.stream(item, row)
            prompt = item["input_ids"]
            cap = item["max_tokens"]
            pair.require(fixed._int(cap, 2, 4096 - len(prompt)), "Invalid native token cap")
            pending[phase].append(_Stream(digest(prompt), len(prompt), cap, row["output_token_ids"],
                                          row["finish"], index + 6))
    return pending


def _admit(event, pending, streams, expected):
    phase = event["phase"]
    for slot in event["slots"]:
        if not slot["admitted"]:
            pair.require("prompt_sha256" not in slot, "Unexpected repeated admission fingerprint")
            continue
        owner = slot["owner_sha256"]
        pair.require(owner not in streams, "Repeated native request owner")
        # At concurrency 16 a case can legitimately occur twice. Consume
        # exactly one matching request for each distinct admitted owner.
        for i, stream in enumerate(pending[phase]):
            if slot["prompt_sha256"] == stream.prompt_sha256 and (phase != "recovery" or i == 0):
                streams[owner] = pending[phase].pop(i)
                expected.append((phase, stream.prompt, stream.cap, stream.group))
                break
        else:
            raise ValueError(f"Unexpected prompt or request order in {phase}")


def _workers(directory, start, mode, widths, sizes):
    calls = rows(directory / fixed.CALLS)
    workers = rows(directory / fixed.WORKER)
    seen = [name for name, _ in groupby(calls, key=lambda c: c["phase"])]
    phases = list(widths)
    pair.require(seen in (phases, ["startup", *phases]), "Missing or reordered native phases")
    lifetime, live = set(), []
    for seq, (call, worker) in enumerate(zip(calls, workers, strict=True)):
        phase = call["phase"]
        # Trimmed Mini warms up with full draft blocks before the live
        # scheduler requests four. A mixed startup may include context slots.
        # Never grant the larger incoming width to recovery or measured work.
        incoming_limit = sizes.verify
        if (phase == "startup" and sizes.draft > sizes.verify
                and worker.get("requested_steps") == sizes.draft
                and all(s["incoming"] == 0 or (s["incoming"] == sizes.draft and s["width"] == sizes.draft+1)
                        for s in worker["slots"])):
            incoming_limit = sizes.draft
        kind = fixed._worker(call, worker, seq, start, mode, max_live_reqs=widths.get(phase, 16),
                             draft=sizes.draft, verify=incoming_limit)
        if kind and call["num_reqs"] == 1 and call["width"] == sizes.verify+1:
            lifetime.add(call["execution"])
        if phase != "startup":
            live.append((call, worker, kind))
    pair.require(read(directory / fixed.LIFETIME) == dict(speculator=fixed.SPECULATOR,
                 modes=sorted(lifetime), width=sizes.draft+1), "Wrong native lifetime execution")
    return live


def _complete(seq, event, call, worker, kind, owners, streams, accepted, counts):
    retired = 0
    for slot, w in zip(event["slots"], worker["slots"], strict=True):
        key = w["owner_sha256"]
        owner, stream = owners[key], streams[key]
        previous = owner.output
        # Stock scheduler counters observe acceptance before EOS/cap trimming.
        # The committed slice and the next computed position use the trimmed
        # count. In-flight work returned after finish contributes neither.
        value = owner.complete(seq, slot, w, bool(call["draft_tokens"]),
                               stop_at=len(stream.ids) if stream.finish == "stop" else None)
        if slot["retired"]:
            pair.require("emitted_sha256" not in slot, "Retired slot emitted output")
            retired += 1
            continue
        fixed._match(slot, f"Emitted tokens differ at {seq}",
                     emitted_sha256=digest(stream.ids[previous:owner.output]))
        if value is not None:
            accepted.append(value)
    counts["retired_slots"] += retired
    if retired:
        counts["retired_calls"] += 1
    elif not kind:
        # K=0 says nothing about incoming verification. A terminal call can
        # contribute to acceptance, but neither path earns draft replay credit.
        counts["terminal" if call["draft_tokens"] else "context_only"] += 1
    else:
        counts[kind] += 1
        if kind in ("serial", "batched"):
            counts["max_live_batch"] = max(counts["max_live_batch"], call["num_reqs"])


def verify_calls(directory, start_id, plan, groups, counters, evidence):
    """Check one native engine from admitted requests through final returns."""
    try:
        return _verify(directory, start_id, plan, groups, counters, evidence)
    except (KeyError, IndexError, TypeError, AttributeError, FileNotFoundError) as exc:
        raise ValueError("Missing or malformed native DSpark evidence") from exc


def _verify(directory, start_id, plan, groups, counters, evidence):
    pair.require(isinstance(start_id, str) and start_id and type(plan["concurrency"]) is int
                 and groups == pair.cohorts(plan),
                 "Changed native start or cohorts")
    phases = pair.phases(groups)
    widths = {"recovery": 2, **{p: len(g) for p, g in zip(phases, groups, strict=True)}}
    marker = dict(version=3, start_id=start_id, smoke=False)
    pair.require(canonical(read(directory / fixed.MARKER)) == canonical(marker)
                 and read(directory / fixed.PHASE) == dict(start_id=start_id, phase=phases[-1]),
                 "Missing or stale native proof marker")
    pending = _streams(directory, plan, groups, evidence)
    sizes = width(plan.get("width_arm"))
    live = _workers(directory, start_id, plan["mode"], widths, sizes)
    counts = {p: Counter() for p in widths}
    accepted = {p: [] for p in widths}
    owners, streams, expected, paired = {}, {}, [], set()
    issued = completed = 0
    for event in rows(directory / fixed.SCHEDULE):
        returned = event["returned"]
        seq = completed if returned else issued
        pair.require(type(returned) is bool and seq < len(live) and (not returned or completed < issued),
                     "Orphan native scheduler event")
        call, worker, kind = live[seq]
        phase = call["phase"]
        fixed._match(event, f"Native scheduler phase, start or sequence at {seq}",
                     seq=seq, phase=phase, start_sha256=digest(start_id))
        if returned:
            _complete(seq, event, call, worker, kind, owners, streams, accepted[phase], counts[phase])
            completed += 1
            continue
        if issued and live[seq-1][0]["phase"] != phase:
            pair.require(issued == completed, "Undrained native phase")
        _admit(event, pending, streams, expected)
        fixed._issue(seq, event, worker, call, owners, expected, concurrent=widths[phase] > 1,
                     draft=sizes.draft, verify=sizes.verify)
        if phase == "recovery" and call["num_reqs"] == 2:
            paired.update(owners[s["owner_sha256"]].group for s in worker["slots"])
        issued += 1
    pair.require(issued == completed == len(live) and not any(pending.values())
                 and all(o.finished and not o.holds for o in owners.values()),
                 "Missing native request, return or finish")
    pair.require(paired == {2, 3} and counts["recovery"]["serial"], "Missing native recovery")
    for phase, data in zip(phases, counters, strict=True):
        pair.require(counts[phase]["max_live_batch"] == widths[phase],
                     f"Missing full live verification in {phase}")
        fixed._counters(data, accepted[phase], widths[phase], len(accepted[phase]), allow_zero=True,
                        draft=sizes.draft, verify=sizes.verify)
        counts[phase]["verified_steps"] = len(accepted[phase])
        counts[phase]["accepted"] = sum(accepted[phase])
    files = (fixed.MARKER, fixed.PHASE, fixed.SCHEDULE, fixed.CALLS, fixed.WORKER, fixed.LIFETIME,
             "isolation.json")
    hashes = {name: sha(directory / name) for name in files}
    hashes.update(counters=digest(counters), batches=digest(evidence), cases=digest(plan["cases"]))
    return dict(version=3, mode=plan["mode"], by_phase={p: dict(c) for p, c in counts.items()},
                requests=len(owners), retired_slots=sum(c["retired_slots"] for c in counts.values()),
                measured_steps=sum(len(accepted[p]) for p in phases[3:]), proof_sha256=digest(hashes))
