"""Bounded, allowlisted public summaries for a retained private results directory."""

import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from gates import PLAN, S, need

from cdna2 import dspark_observe
from cdna2.io import digest, read, sha
from scripts import intuit_study, mini_screen
from scripts.mi210.decode_trace import KERNELS

FILES = set(
    """heartbeat.json watchdog.json status.json telemetry.jsonl receipt.json dispatch.json worker-0.json
short.json first.json teacher-isolation.jsonl greedy-isolation.jsonl recall-frames.json
choice-auto-frames.json choice-none-frames.json choice-required-frames.json choice-named-frames.json chunked.json chunked-prefill.json parity.json split-differences.json
split5-differences.json effort-none.jsonl effort-low.jsonl components.jsonl counters.json graphs.json
result.json requests.jsonl warmups.jsonl hbm.jsonl draft.json draft-execution.json draft-verification.json
draft-calls.jsonl draft-schedule.jsonl draft-worker.jsonl isolation.json choice-required-check.json choice-auto-check.json choice-named-check.json
choice-none-check.json choice-auto.json choice-none.json choice-required.json choice-named.json""".split()
)
XML = {j["name"] + ".xml" for j in PLAN["jobs"] if "pytest" in j["argv"]}
JOBS = {j["name"] for j in PLAN["jobs"]}
NATIVE = {f"native-r{r}-c{n}-{kind}" for r in (3, 5) for n in (1, 2) for kind in ("eager", "graph")}
PROFILES = {"profile-ordinary": "none", "profile-dspark": "dspark"}
# Positive field selection. Unknown keys can themselves be private or contain prompts.
FIELDS = (
    set(
        """time job free hbm_devices total_bytes used_bytes busy_percent temperature_millicelsius host_ram_available_bytes
host_load cpu_ticks idle_ticks state deadline requires code detail start timeout end count scores worst_isolation
position score_failures mode method prefix_cache engine rank workers graph_replay_verified full_graph_counts
build_sha256 build diagnostic unsplit stream_match max_difference checks case stage layer loop_pass differing
coordinate max_abs difference tolerance passed verdict geometry repetition slot first partial log2_lse
partial_changes exact_live_partials fixed_input_match fixed_input_changes convolution_history cache_misses
positions history replay_misses substitution_residuals raw_finish contract choice finish generated generated_sha256
first_text first_thinking_end thinking_blocks visible_chars reasoning_count reasoning_agrees raw_calls parsed_calls
repeated_8grams max_8gram_count eos malformed stop_policy reasoning_effort reasoning_tokens prompt_tokens
completion_tokens max_tokens request_sha256 prompt_sha256 length token_match score_difference alignment
prefill_count decode_count prefill_sum decode_sum steps proposed accepted verified full_counts minimum target_width
gates_passed greedy_parity paired_decode_speedup median_decode_tps median_ttft_s median_total_s starts
mean_prefill_s mean_decode_s peak_hbm_bytes counters acceptance accepted_per_step acceptance_by_position
warmups blocks smoke input_tokens output_tokens tpot_s ttft_s first_event_tokens token_events block concurrency
status done modes phase by_phase lifetime_modes measured_serial calls_sha256 execution scheduled is_prefilling
version measured_terminal proof_sha256 worker_sha256 schedule_sha256 legacy_refusals retired_slots
native_plan graph_only repeats measured_batches report_sha256 answers_sha256 summary_sha256
target_replays live_draft_replays graph_sha256 trace synthetic emitted scheduled_tokens empty_steps
graph_launches scheduled_replays extra_launches kernel_calls kernel_ms kernel_ms_per_token kernel_ms_per_step
kernel_span_ms busy_ms uncovered_ms uncovered_pct overlap_ms busy_ms_per_token uncovered_ms_per_token
roles trace_sha256 quantisation grouped linear attention draft routing other total_ms share_pct ms_per_token kernels
context terminal retired/context retired/eager retired/decode-graph
has_prefill decode_graph_eligible seq num_reqs width query_width draft_tokens padded matched
visible calls paired_ratio scores deviation elapsed
receipt_failure graph_replay_verified failures skipped errors tests vllm""".split()
    )
    | JOBS
    | NATIVE
    | intuit_study.JOBS.keys()
    | mini_screen.JOBS.keys()
    | mini_screen.ROUTES.keys()
    | {"route_calls", "visits_per_call", "reference_sha256", "excluded", "route_groups", "prefill_or_partial",
       "retired", "padded_or_terminal", "experts_by_rows", "closest", "spread", "pair", "reuse", "skew",
       "uniform", "8/nvfp4", "8/mxfp8", "16/nvfp4", "16/mxfp8"}
    | {"rotate-1", "rotate-5", "rotate-8", "rotate-10", "rotate-16", "changed", "rotated_ratio"}
    | PROFILES.keys()
    | KERNELS
    | {"none", "dspark", "decode", "teacher"}
)


def field(key):
    return key in FIELDS or re.fullmatch(
        r"\d{1,3}|pos[0-6]|(?:warmup|measured)-\d+|[05]-(?:decode|teacher)-[256]|(?:decode|teacher)_\d+|(?:serial|startup|batched|prefill|mixed)/(?:eager|decode-graph)",
        key,
    )


def hashed(b):
    return hashlib.sha256(b).hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode()


def scrub(v):
    if isinstance(v, dict):
        result = {}
        for key, x in v.items():
            if key == "graph_only" and x is not True:
                continue
            if field(key):
                result[key] = scrub(x)
        return result
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, str):
        if v == "synthetic":
            return v
        if re.fullmatch(
            r"[a-f0-9]{64}|vllm-0\.35\.0-native|(?:thinking|text|call|ended|role|between|pass|failed|blocked|refused|skipped|finished|timeout|eager|decode-graph|dspark|none|named|required|auto|startup|recovery|low|stop|tool_calls|length|serial|prefill|mixed|bfloat16|nvfp4|mxfp8|armed|fired|attention|attention_conv|gated_output|conv_x|runtime_cpu|gpu|architecture|register|witness|chunked|smoke|graph)|(?:screening|confirmation|measured|warmup|chunked|history)-?[_0-9]+|(?:trace|model)-(?:eager|unsplit|decode-graph|graph)(?:-check)?",
            v,
        ):
            return v
        return "sha256-" + hashed(encode(v))
    return v


def _native_mode(report):
    """An absent eager digest is legitimate only for eager or explicit graph-only runs."""
    modes = {row["mode"] for row in report["pairs"]}
    if len(modes) != 1 or not modes <= {"eager", "decode-graph"}:
        raise ValueError("Missing or mixed native modes")
    mode, = modes
    if any(proof["mode"] != mode for proof in report["draft_proofs"]):
        raise ValueError("Changed native proof mode")
    if "eager_sha256" not in report:
        raise ValueError("Missing native eager binding")
    eager = report["eager_sha256"]
    if "graph_only" in report:
        if report["graph_only"] is not True or mode != "decode-graph" or eager is not None:
            raise ValueError("Invalid graph-only native report")
    elif mode == "decode-graph":
        if not isinstance(eager, str) or not re.fullmatch("[a-f0-9]{64}", eager):
            raise ValueError("Missing native eager binding")
    elif eager is not None:
        raise ValueError("Unexpected native eager binding")
    return mode


def _native_binding(name, record, report, checksum):
    mode = "decode-graph" if name.endswith("-graph") else "eager"
    detail = record["detail"]
    need(record["state"] == "pass" and type(record["code"]) is int and record["code"] == 0
         and checksum == detail["report_sha256"] and _native_mode(report) == mode
         and detail.get("mode", mode) == mode
         and ("graph_only" in detail) == ("graph_only" in report)
         and ("graph_only" not in detail or detail["graph_only"] is True),
         "Native status and report disagree")


def _passed_native(state):
    passed = {name for name in NATIVE if state.get(name, {}).get("state") == "pass"}
    variants = {"graph_only" in state[name].get("detail", {}) for name in passed}
    need(len(variants) <= 1, "Mixed native plans")
    if variants == {False}:
        need(all(name.removesuffix("-graph") + "-eager" in passed
                 for name in passed if name.endswith("-graph")), "Missing native eager sibling")
    return passed


def native_summary(report):
    """Keep native measurements identifiable without exporting the private inventory."""
    source = report["source"]
    if source not in ("device", "synthetic") or report["diagnostic"] is not True:
        raise ValueError("Unknown native evidence origin")
    _native_mode(report)
    # Case names come from the public manifest. Leave unrecognized labels
    # hashed and never forward the request bodies, token IDs or event data.
    known = {item["name"] for item in read(S / "configs/dspark-workloads.json")}
    pairs = []
    for row in report["pairs"]:
        name = row["workload"]
        item = {key: scrub(row[key]) for key in ("mode", "engine", "concurrency", "lengths", "frames",
                "held_out", "inputs", "generated", "accepted_per_step", "counters")}
        item["workload"] = name if set(name.split("+")) <= known else hashed(encode(name))
        for arm in ("none", "dspark"):
            item[arm] = {key: scrub(row[arm][key]) for key in
                         ("ttft_s", "decode_tps", "total_s", "peak_hbm_bytes", "throughput_tps")}
        pairs.append(item)
    proofs = []
    for proof in report["draft_proofs"]:
        item = {key: scrub(proof[key]) for key in
                ("version", "mode", "requests", "retired_slots", "measured_steps", "proof_sha256")}
        item["by_phase"] = {phase: {key: scrub(v) for key, v in counts.items() if key in (
            "serial", "batched", "prefill", "mixed", "context_only", "terminal", "retired_calls",
            "retired_slots", "max_live_batch", "verified_steps", "accepted")}
            for phase, counts in proof["by_phase"].items()
            if re.fullmatch(r"recovery|warmup-[1-3]|measured-(?:[0-9]|[1-5][0-9])", phase)}
        proofs.append(item)
    summary = dict(source=source, diagnostic=True, pairs=pairs, draft_proofs=proofs,
                   reference=scrub(report["reference"]), eager_sha256=scrub(report["eager_sha256"]))
    if "graph_only" in report:
        summary["graph_only"] = True
    return summary


def summarize(f):
    if f.name in (dspark_observe.SCHEDULE, dspark_observe.WORKER):
        marker = f.parent / dspark_observe.MARKER
        native = marker.is_file() and read(marker)["version"] == 3
        with f.open("rb") as stream:
            return b"".join(encode(dspark_observe.summary(json.loads(b), native=native))
                            for b in stream if b.strip())
    if f.name in XML:
        return encode(
            [
                dict(
                    case_sha256=hashed(encode([t.get("classname"), t.get("name")])),
                    outcome=next((c.tag for c in t if c.tag in ("failure", "error", "skipped")), "pass"),
                    digest=hashed(ET.tostring(t)),
                )
                for t in ET.parse(f).iter("testcase")
            ]
        )
    if f.suffix == ".jsonl":
        return b"".join(encode(scrub(json.loads(b))) for b in f.open("rb") if b.strip())
    if f.name.startswith("choice-") and not f.name.endswith(("-check.json", "-frames.json")):
        (a,) = read(f)["choices"]
        message = a["message"]
        return encode(
            scrub(
                dict(
                    finish=a.get("finish_reason"),
                    generated=len(a.get("token_ids") or []),
                    calls=len(message.get("tool_calls") or []),
                    visible=len(message.get("content") or ""),
                )
            )
        )
    data = read(f)
    if f.name == "result.json" and isinstance(data, dict) and "draft_proofs" in data:
        return encode(native_summary(data))
    return encode(scrub(data))


def native_reports(src):
    # The supervisor has already reconstructed these reports from private
    # receipts. Do not traverse native engine directories or export partials.
    status = src / "status.json"
    if not status.is_file() or status.is_symlink():
        return
    state = read(status)
    _passed_native(state)
    for name, record in state.items():
        if name in intuit_study.JOBS.keys() | mini_screen.JOBS.keys() and record.get("state") == "pass":
            path = src / name / "comparison/result.json"
            need(record["code"] == 0 and path.is_file() and path.stat().st_size < 32 * 2**20
                 and not any(p.is_symlink() for p in (path, path.parent, path.parent.parent)), "Missing study report")
            payload = path.read_bytes()
            checksum = hashed(payload)
            need(checksum == record["detail"]["report_sha256"], "Changed study report")
            data = json.loads(payload)
            if name in mini_screen.JOBS:
                need(data["job"] == name, "Wrong screening job")
                summary = mini_screen.public(data)
            else:
                summary = intuit_study.public(name, data)
            need(digest(summary) == record["detail"]["summary_sha256"], "Changed study summary")
            yield name + "/result.json", checksum, encode(summary)
            continue
        if name not in NATIVE | PROFILES.keys() or record.get("state") != "pass":
            continue
        if name in PROFILES:
            path = src / name / "result.json"
            need(record["code"] == 0 and path.is_file() and not path.is_symlink()
                 and not path.parent.is_symlink() and path.stat().st_size < 32768, "invalid profile report")
            payload = path.read_bytes()
            checksum = hashed(payload)
            need(checksum == record["detail"]["report_sha256"], "changed profile report")
            report = json.loads(payload)
            origin = report["source"]
            need(origin in ("device", "synthetic") and report["trace"]["synthetic"] is (origin == "synthetic")
                 and report["method"] == report["trace"]["method"] == PROFILES[name]
                 and report["diagnostic"] is True, "wrong profile evidence")
            yield name + "/result.json", checksum, encode(dict(scrub(report), source=origin, diagnostic=True))
            continue
        folder, kind = name.rsplit("-", 1)
        mode = "eager" if kind == "eager" else "decode-graph"
        path = src / folder / mode / "result.json"
        need(record["code"] == 0 and path.is_file()
             and not any(p.is_symlink() for p in (path, path.parent, path.parent.parent))
             and path.stat().st_size <= 32 * 2**20, "missing or invalid native report")
        payload = path.read_bytes()
        checksum = hashed(payload)
        need(checksum == record["detail"]["report_sha256"], "changed native report")
        report = json.loads(payload)
        _native_binding(name, record, report, checksum)
        yield name + "/result.json", checksum, encode(native_summary(report))


def ordinary_files(src):
    for path, folders, files in os.walk(src):
        if Path(path) == src:
            folders[:] = [folder for folder in folders if not folder.startswith(
                ("native-", "profile-", "intuit-", "mini-screen", "mini-final-", "mini-routes-", "rotate-"))]
        for name in files:
            if name in FILES or name in XML:
                yield Path(path) / name


def pack(src, dest):
    need(not dest.with_suffix(".zip.sha256").exists(), "existing sidecar")
    files = {"plan.json": (S / "plan.json").read_bytes()}
    skipped = []
    raw = {}
    directories = {}
    size = 0
    for name, checksum, payload in native_reports(src):
        files[name] = payload
        raw[name] = checksum
        size += len(payload)
    for p in sorted(ordinary_files(src)):
        if (
            not p.is_file()
            or p.is_symlink()
            or not p.resolve().is_relative_to(src.resolve())
        ):
            continue
        parts = p.relative_to(src).parts[:-1]
        if any(t in ("logs", "traces", "cache", "private") for t in parts):
            continue
        # Omit machine paths, start IDs and random directory suffixes.
        route = [
            t
            if t in JOBS or re.fullmatch("(?:none|dspark)-[01]", t)
            else directories.setdefault(t, f"server-{len(directories)}")
            for t in parts
        ]
        n = "/".join([*route, p.name])
        need(n not in raw, "duplicate report")
        if p.stat().st_size > 32 * 2**20:
            skipped.append(n)
            continue
        raw[n] = sha(p)
        try:
            payload = summarize(p)
            size += len(payload)
            if size >= 128 * 2**20:
                raise OverflowError("redacted size")
            files[n + (".summary.json" if p.suffix == ".xml" else "")] = payload
        except (ValueError, ET.ParseError, KeyError, TypeError):
            skipped.append(n)
    files["index.json"] = encode(dict(raw=raw, malformed_or_large=skipped))
    need(sum(map(len, files.values())) < 128 * 2**20, "redacted export limit")
    files["SHA256SUMS.json"] = encode({k: hashed(v) for k, v in files.items()})
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        for name, b in files.items():
            z.writestr(name, b)
    with dest.with_suffix(".zip.sha256").open("x") as sidecar:
        sidecar.write(sha(dest) + "  " + dest.name + "\n")
    return verify(dest)


def _verify_native(z, index):
    # Status binds the private file hash. Only the redacted summary is in the zip.
    state = json.loads(z.read("status.json")) if "status.json" in index else {}
    for name in mini_screen.JOBS:
        path = name + "/result.json"
        need((path in index) == (state.get(name, {}).get("state") == "pass"), "Screen summary coverage")
        if path in index:
            record = state[name]
            data = json.loads(z.read(path))
            need(record["code"] == 0 and record["detail"]["report_sha256"] ==
                 json.loads(z.read("index.json"))["raw"][path]
                 and digest(data) == record["detail"]["summary_sha256"]
                 and data["job"] == name and data["source"] in ("device", "synthetic")
                 and data["diagnostic"] is True and data["qualified"] is False
                 and data["selected"] in mini_screen.ARMS, "Inconsistent screening result")
    for name in intuit_study.JOBS:
        path = name + "/result.json"
        need((path in index) == (state.get(name, {}).get("state") == "pass"), "Intuit summary coverage")
        if path in index:
            record = state[name]
            summary = json.loads(z.read(path))
            need(record["code"] == 0 and record["detail"]["report_sha256"] ==
                 json.loads(z.read("index.json"))["raw"][path]
                 and digest(summary) == record["detail"]["summary_sha256"]
                 and summary == intuit_study.public(name, summary), "Inconsistent Intuit summary")
    passed = _passed_native(state)
    need(passed == {name for name in NATIVE if name + "/result.json" in index},
         "Missing or unexpected native summary")
    if not passed:
        return
    raw = json.loads(z.read("index.json"))["raw"]
    for name in passed:
        path = name + "/result.json"
        summary = json.loads(z.read(path))
        _native_binding(name, state[name], summary, raw.get(path))


def verify(dest):
    need(dest.with_suffix(".zip.sha256").read_text().split() == [sha(dest), dest.name], "outer checksum")
    with zipfile.ZipFile(dest) as z:
        names = z.namelist()
        need(
            len(set(names)) == len(names) and sum(a.file_size for a in z.infolist()) <= 160 * 2**20,
            "limits",
        )
        need(z.read("plan.json") == (S / "plan.json").read_bytes(), "changed plan")
        index = json.loads(z.read("SHA256SUMS.json"))
        need(
            {"index.json", "plan.json"} <= set(index) and set(index) | {"SHA256SUMS.json"} == set(names),
            "inventory",
        )
        for n, d in index.items():
            allowed = FILES | {x + ".summary.json" for x in XML} | {"plan.json", "index.json"}
            need(
                n.split("/")[-1] in allowed
                and all(
                    t in JOBS or (t in NATIVE | PROFILES.keys() | intuit_study.JOBS.keys() | mini_screen.JOBS.keys()
                                  and n == t + "/result.json")
                    or re.fullmatch("(?:server-[0-9]+|(?:dspark|none)-[01])", t)
                    for t in n.split("/")[:-1]
                ),
                "unexpected report",
            )
            need(
                not n.startswith("/")
                and ".." not in n.split("/")
                and ":" not in n
                and "\\" not in n
                and d == hashed(z.read(n)),
                "member",
            )
        _verify_native(z, index)
    return dict(members=len(index), sha256=sha(dest), bytes=dest.stat().st_size)


if __name__ == "__main__":
    import sys

    print(verify(Path(sys.argv[1])))
