import json
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from tests.helpers import dspark_device, dspark_pair
from tests.helpers.dspark_pair import require
from tests.helpers.mini_kv_plan import check_worker
from vllm_cdna2 import serve
from vllm_cdna2.io import canonical, digest, read, rows, save
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import draft_evidence, dspark_observe
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

SAMPLING = dict(
    temperature=1.0,
    top_p=1.0,
    top_k=-1,
    min_p=0.0,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
)


def initialize(directory, settings):
    directory.mkdir(parents=True)
    start = uuid.uuid4().hex
    save(directory / "mini-dspark.json", settings)
    save(directory / "verifier-enable.json", dict(table=digest(joint.TABLE)))
    save(directory / dspark_observe.MARKER, dict(version=3, start_id=start, smoke=False))
    dspark_pair.mark(directory, start, "startup")


def check(directory, settings, formats, *, width_arm=None, table=None, prefill_keys=(), tp=1):
    arm, sampler = settings["target"], settings["sampler"]
    require(canonical(read(directory / "mini-dspark.json")) == canonical(settings), "Different launch")
    directories = draft_evidence.worker_directories(directory, tp)
    require(
        sorted(path.name for path in Path(directory).glob("worker-*.json"))
        == sorted(f"worker-{rank}.json" for rank in range(tp)),
        "Missing per-rank worker evidence",
    )
    for rank in range(tp):
        check_worker(
            read(directory / f"worker-{rank}.json"),
            "control" if arm == "bf16" else arm,
            settings["site_sha256"],
            formats,
            method="dspark",
            rank=rank,
        )
        output = directories[rank]
        require(read(output / "draft.json") == dspark.expected_dispatch(width_arm), "Different draft")
        expected = dict(
            target=arm,
            sampler=sampler,
            rejection="standard",
            layout=joint.layout(arm, tp),
            bound=dict(full=8, local=40, conv=48, draft=3),
            logits_shape=[4, 7, 200058] if sampler == "probabilistic" else None,
        )
        if tp > 1:
            expected.update(rank=rank, tp=tp, status="verified")
        require(canonical(read(output / "joint.json")) == canonical(expected), "Wrong KV or sampler")
    table = joint.TABLE if table is None else table
    keys = ["expert/" + k for k in table["expert"]]
    require(
        read(directory / "verifier-dispatch.json")
        == dict(table=digest(table), keys=sorted(keys + list(prefill_keys))),
        "Missing packed verifier dispatch",
    )


def request(item, seed, *, fixed=False):
    require(type(seed) is int and 0 <= seed < 2**31, "Invalid sampling seed")
    return dict(
        dspark_device.request(item["input_ids"], item["max_tokens"]),
        **SAMPLING,
        seed=seed,
        stream=True,
        stream_options={"include_usage": True},
        ignore_eos=fixed,
    )


def drain_probe(sampled):
    # The 160 and 256 lanes finished one store apart on the probabilistic
    # screen. Separate their tails without changing any application workload.
    caps = (32, 96, 112, 256) if sampled else (32, 96, 160, 256)
    return [dict(input_ids=[130 + i] * 32, max_tokens=k) for i, k in enumerate(caps)]


def batch(items, seed, *, hits=None, probe=False, boundary=False):
    """Run a single C1/C4 cohort on a previously admitted loopback server."""
    n = len(items)
    require(n in (1, 4), "Only C1 and C4 are benchmark loads")
    if boundary:
        require(
            n == 1
            and hits is None
            and not probe
            and items[0]["max_tokens"] == 256
            and len(items[0]["input_ids"]) in (3824, 3840),
            "Wrong boundary probe",
        )
    elif probe:
        require(
            items in (drain_probe(False), drain_probe(True)) and hits in (None, 0), "Wrong shrinking batch"
        )
    elif hits is not None:
        require(type(hits) is int and hits in (0, 16384, 262144), "Invalid history")
        require(n == 1 or hits > 0, "Cold fills must be serial")
        require(
            all(x["max_tokens"] == 256 and len(x["input_ids"]) + 256 <= joint.LONG for x in items),
            "Wrong long request limit",
        )
        if hits:
            require(
                all(
                    x["input_ids"][:hits] == items[0]["input_ids"][:hits]
                    and len(x["input_ids"]) - hits in ((32,) if n == 4 else (32, 512))
                    for x in items
                )
                and len({x["input_ids"][hits] for x in items}) == n,
                "Invalid shared suffixes",
            )
    barrier = Barrier(n, timeout=30)

    def query(item):
        body = request(item, seed, fixed=probe or boundary or hits is not None)
        req = urllib.request.Request(
            serve.ADDRESS + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        barrier.wait()
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=6600 if hits == 0 else 300) as response:
            row = dspark_device.parse(response, start, report_cache=hits is not None)
        if hits is None and not probe and not boundary:
            dspark_pair.stream(item, row)
        else:
            require(row.get("cached_tokens") == hits, "Invalid long turn: unexpected prefix cache hit count")
            require(
                row["finish"] == "length"
                and row["prompt_token_ids"] == item["input_ids"]
                and row["prompt_tokens"] == len(item["input_ids"])
                and row["completion_tokens"] == len(row["output_token_ids"]) == item["max_tokens"]
                and all(type(t) is int and 0 <= t < 200058 for t in row["output_token_ids"])
                and row["first_event_tokens"] == 1
                and row["last"] > row["first"],
                "Invalid long turn",
            )
        return row

    with ThreadPoolExecutor(max_workers=n) as pool:
        result = list(pool.map(query, items))
    require(max(r["first"] for r in result) < min(r["last"] for r in result), "Missing decode overlap")
    return result


def measure(directory, index, items, seed, *, hits=None, probe=False, boundary=False):
    """Bind a cohort to the observed scheduler phase. Return timing and hashes only."""
    settings = read(directory / "mini-dspark.json")
    if probe:
        require(
            items == drain_probe(settings["sampler"] == "probabilistic") and seed == 121700,
            "Wrong sampler probe or seed",
        )
    from tests.helpers.mini_headroom import WINDOW, save_outputs

    candidate = settings["length"] == WINDOW
    require((settings["length"] in (joint.LONG, WINDOW)) == (hits is not None), "Unexpected cache policy")
    if candidate:
        require(
            settings["target"] == "bf16"
            and settings["sampler"] == "greedy"
            and settings.get("diagnostic_only") is True,
            "Invalid long candidate",
        )
    phase = f"measured-{index}"
    start = read(directory / dspark_observe.MARKER)["start_id"]
    require(
        type(index) is int
        and index >= 0
        and all(row["phase"] != phase for row in rows(directory / dspark_observe.SCHEDULE)),
        "Expected a fresh measurement phase",
    )
    dspark_pair.mark(directory, start, phase)
    result = batch(items, seed, hits=hits, probe=probe, **({"boundary": True} if boundary else {}))
    if settings.get("chunk_probe") and candidate and hits == 262144:
        save(
            directory / (phase + "-clock.json"),
            [
                dict(
                    prompt=digest(r["prompt_token_ids"]),
                    start=r["start"],
                    first=r["first"],
                    last=r["last"],
                    end=r["end"],
                    hits=r["cached_tokens"],
                    tokens=r["completion_tokens"],
                )
                for r in result
            ],
        )
    if boundary or candidate:
        save_outputs(directory, phase, result, seed)
    dspark_observe.wait_for_returns(directory, phase, native_size=len(items))
    return verify_streams(
        directory, start, phase, items, result, seed, hits=hits, probe=probe, headroom=candidate
    )


def verify_streams(
    directory,
    start,
    phase,
    items,
    result,
    seed,
    *,
    hits=None,
    probe=False,
    clients=None,
    depth=7,
    headroom=False,
    batch_policy=None,
    tp=1,
):
    """Check actual admissions, ownership and both graph paths, including refilled slots."""
    n = len(items) if clients is None else clients
    require(n in (1, 2, 4) and n <= len(items) == len(result) and depth in (4, 7), "Wrong study load")
    directories = draft_evidence.worker_directories(directory, tp)
    call_order = (
        "seq",
        "phase",
        "execution",
        "requested_steps",
        "speculator",
        "query_width",
        "num_reqs",
        "scheduled",
        "is_prefilling",
        "has_prefill",
        "draft_tokens",
        "width",
        "padded",
        "decode_graph_eligible",
    )
    worker_order = (
        "seq",
        "phase",
        "start_sha256",
        "execution",
        "requested_steps",
        "replays",
        "graph_reqs",
        "generations",
        "storage",
    )

    def collect(filename, keys):
        streams = [rows(path / filename) for path in directories]
        for stream in streams[1:]:
            if len(stream) != len(streams[0]):
                raise ValueError("Inconsistent per-rank DSpark evidence")
            for left, right in zip(streams[0], stream, strict=True):
                if any(left.get(key) != right.get(key) for key in keys):
                    raise ValueError("Inconsistent per-rank DSpark evidence")
                if "slots" in left and left["slots"] != right["slots"]:
                    raise ValueError("Inconsistent per-rank DSpark slots")
        return streams[0]

    def records(file):
        data = [r for r in rows(directory / file) if r["phase"] == phase]
        require(data and all(r["start_sha256"] == digest(start) for r in data), "Stale DSpark phase")
        return data

    events = records(dspark_observe.SCHEDULE)
    schedule = [r for r in events if not r["returned"]]
    returns = [r for r in events if r["returned"]]
    admitted = [x for r in schedule for x in r["slots"] if x["admitted"]]
    require(
        sorted(x["prompt_sha256"] for x in admitted) == sorted(digest(x["input_ids"]) for x in items)
        and all(
            x["computed"] == (hits[x["prompt_sha256"]] if isinstance(hits, dict) else hits or 0)
            for x in admitted
        )
        and all(not r["preempted"] for r in schedule),
        "Wrong admissions, prefix or preemption",
    )
    streams = {digest(r["prompt_token_ids"]): r for r in result}
    owners = {s["owner_sha256"]: streams[s["prompt_sha256"]] for s in admitted}
    require(len(owners) == len(streams) == len(items), "Duplicate prompt or owner")
    positions = dict.fromkeys(owners, 0)
    active = {}
    calls = [r for r in collect("draft-calls.jsonl", call_order + ("slots",)) if r["phase"] == phase]
    live, target, assigned = [], [], {}
    previous = {}
    verified, live_targets = [], []
    workers = [r for r in collect(dspark_observe.WORKER, worker_order) if r["phase"] == phase]
    if headroom:
        from tests.helpers.mini_headroom import check_step

        for stream in (schedule, returns, calls, workers):
            require(
                stream
                and [r["seq"] for r in stream]
                == list(range(stream[0]["seq"], stream[0]["seq"] + len(schedule))),
                "Long trace gap",
            )
    for issue, ret, call, worker in zip(schedule, returns, calls, workers, strict=True):
        slots = worker["slots"]
        budget = depth
        incoming = depth
        if batch_policy is not None:
            require(
                depth == 7 and clients is not None and not (hits or headroom or probe),
                "Expected a short seven-proposal load study",
            )
            (budget,) = [k for lo, hi, k in batch_policy if lo <= len(slots) <= hi]
            require(
                worker["requested_steps"] == (0 if issue["skip_drafts"] else budget),
                "Wrong next draft budget",
            )
            # A prefill admission changes the next budget, never the proposals
            # already waiting for a surviving request. Track by owner, not slot.
            widths = set()
            for slot, prefill, returned in zip(slots, call["is_prefilling"], ret["slots"], strict=True):
                owner = slot["owner_sha256"]
                if not prefill:
                    require(
                        slot["incoming"] == previous.get(owner) and slot["incoming"] in (4, 7),
                        "Incoming drafts differ from previous schedule",
                    )
                    widths.add(slot["incoming"])
                    if not returned["retired"]:
                        require(
                            returned["proposed"] == returned["verified"] == slot["incoming"]
                            and returned["sampled"] > 0,
                            "Partial verification",
                        )
                        verified.append(slot["incoming"])
                previous[owner] = worker["requested_steps"]
            require(len(widths) <= 1, "Nonuniform live decode widths")
            incoming = next(iter(widths), budget)
        require(
            call["start_id"] == start
            and issue["seq"] == ret["seq"]
            and issue["configured_steps"] == budget
            and issue["skip_drafts"] is (call["requested_steps"] == 0)
            and call["speculator"] == "MiniDSparkSpeculator"
            and call["query_width"] == depth + 1
            and call["seq"] == worker["seq"]
            and call["execution"] == worker["execution"]
            and call["scheduled"] == [s["width"] for s in slots]
            and call["draft_tokens"] == sum(s["incoming"] for s in slots)
            and call["requested_steps"] == worker["requested_steps"],
            "Different draft observations",
        )
        scheduled = {s["owner_sha256"]: (s["width"], s["incoming"]) for s in issue["slots"]}
        if clients is not None:
            for s in issue["slots"]:
                owner = s["owner_sha256"]
                require(s["admitted"] == (owner not in assigned), "Missing or premature admission")
            for slot in slots:
                owner = slot["owner_sha256"]
                if owner not in assigned:
                    require(slot["slot"] not in active, "Refilled a live slot")
                    active[slot["slot"]] = owner
        require(
            0 < len(scheduled) == len(issue["slots"]) == len(slots) == len({s["slot"] for s in slots}) <= n
            and all(0 <= s["slot"] < 4 for s in slots)
            and scheduled == {s["owner_sha256"]: (s["width"], s["incoming"]) for s in slots},
            "Changed scheduler owners or slots",
        )
        if (hits or headroom) and len(slots) > 1:
            require(call["padded"] <= 168, "Multi-reader row limit")
        if headroom:
            check_step(directory, phase, issue, call, worker)
        for s, returned in zip(slots, ret["slots"], strict=True):
            owner = s["owner_sha256"]
            require(owner in owners and owner == returned["owner_sha256"], "Unknown request owner")
            require(assigned.setdefault(owner, s["slot"]) == s["slot"], "Stale request slot")
            row = owners[owner]
            if returned["retired"]:
                require(positions[owner] == row["completion_tokens"], "Premature retirement")
                continue
            end = returned["output_tokens"]
            require(
                positions[owner] <= end <= row["completion_tokens"]
                and end - positions[owner] <= returned["sampled"] <= 1 + s["incoming"]
                and returned["emitted_sha256"] == digest(row["output_token_ids"][positions[owner] : end])
                and returned["finish"] == (row["finish"] if end == row["completion_tokens"] else None),
                "Different committed stream",
            )
            positions[owner] = end
            if clients is not None and returned["finish"] is not None:
                require(active.pop(s["slot"], None) == owner, "Stale slot return")
        kind = dspark_pair.kind_of(call, "decode-graph", depth=incoming, next_depth=budget)
        for slot, prefill in zip(slots, call["is_prefilling"], strict=True):
            require(
                (
                    slot["incoming"] == 0
                    if prefill
                    else (slot["width"], slot["incoming"]) == (incoming + 1, incoming)
                ),
                "Incomplete lane",
            )
        if kind in ("context", "terminal"):
            require(
                worker["replays"] == worker["graph_reqs"] == worker["generations"] == 0
                and worker["storage"] == [[0, call["width"]]],
                "Invalid context-only store",
            )
        if kind in ("serial", "batched", "terminal"):
            require(call["padded"] == call["width"] == (incoming + 1) * len(slots), "Wrong target width")
            target.append(call["width"])
        if kind in ("serial", "batched", "mixed"):
            require(
                worker["execution"] == "decode-graph"
                and worker["replays"] == 1
                and (batch_policy is None or worker["generations"] == 0)
                and worker["graph_reqs"] == len(slots) == call["num_reqs"],
                "Draft fallback or padding",
            )
        # On the last verification the scheduler may request zero *new*
        # proposals. That is a context store, not a graph fallback.
        if kind in ("serial", "batched"):
            live.append(worker["graph_reqs"])
            live_targets.append(call["width"])
    require(
        live and max(live) == n and all(positions[k] == v["completion_tokens"] for k, v in owners.items()),
        "No joint verification or incomplete stream",
    )
    if probe:
        drain = live[live.index(4) :]
        require(
            set(drain) == {4, 3, 2, 1} and drain == sorted(drain, reverse=True), "Missing shrinking replay"
        )
    duration = max(r["end"] for r in result) - min(r["start"] for r in result)
    return dict(
        phase=phase,
        seed=seed,
        clients=n,
        expected_hits=hits,
        **(dict(verified_widths=verified, live_targets=live_targets) if batch_policy is not None else {}),
        draft_widths=[(depth + 1) * size for size in live],
        target_widths=target,
        aggregate_tps=sum(r["completion_tokens"] for r in result) / duration,
        requests=[
            dict(
                prompt=digest(r["prompt_token_ids"]),
                output=digest(r["output_token_ids"]),
                tokens=r["completion_tokens"],
                finish=r["finish"],
                ttft=r["first"] - r["start"],
                elapsed=r["end"] - r["start"],
                decode_tps=(r["completion_tokens"] - 1) / (r["last"] - r["first"]),
            )
            for r in result
        ],
    )
