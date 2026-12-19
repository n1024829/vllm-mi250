"""Receipt checks for the exact 17-job extraction. The returned values are safe summaries."""

import json
import re
import runpy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

R = Path(__file__).resolve().parent
S = R.parents[1]
sys.path.insert(0, str(S))
from cdna2 import (
    chunk_probe,
    draft_evidence,
    dspark,
    isolation,
    layer_probe,
    mini_frames,
    parity_check,
    recall,
)
from cdna2 import spec_bench as bench
from cdna2.io import digest, read, rows, sha
from cdna2.plugin import ARCHITECTURES, METHOD
from cdna2.runtime import runtime, verified_site
from cdna2.serve import serve_command
from cdna2.speculation import spec_args


def need(ok, why):
    if not ok:
        raise ValueError(why)


PLAN = read(S / "plan.json")
SITE = verified_site(S / "staging/mini-parity/site")
PLAN_SHA = sha(S / "plan.json")
need(
    PLAN["sites"]["mini-parity"] == SITE
    and PLAN["jobs"] == runpy.run_path(str(S / "scripts/parity-handoff.py"))["plan"](S)
    and len(PLAN["jobs"]) == 17
    and PLAN["execution_authorized"] is False,
    "plan",
)
MTP = dict(target_revision=dspark.REVISION, tensors=54, **dspark.assets()[dspark.WEIGHT])
CASES = {
    j["name"]: {a.split("::")[0] for a in j["argv"] if a.startswith("tests/")}
    for j in PLAN["jobs"]
    if "pytest" in j["argv"]
}


MODEL_FILE = "tests/tiers/model/test_serving.py"
APPLICATION_NODES = (
    "TestMini::test_lower_effort_application",
    "TestMini::test_application_prompts",
    "TestMiniPrefixCache::test_lower_effort_application",
)
PARITY_NODES = (
    "TestMini::test_cache_replay_suffix_and_reset",
    "TestMiniPrefixCache::test_cache_replay_suffix_and_reset",
    "TestMini::test_chat_tool_and_json",
    *(f"TestMini::test_tool_choice[{choice}]" for choice in ("required", "named", "auto", "none")),
    "TestMini::test_decode_matches_teacher_prefill_and_stream",
    "TestMini::test_batch_isolation",
    "TestMini::test_chunked_prefill_single_vs_batch",
    "TestMini::test_checkpoint_tokenizer_payload_framing",
)


def collected(path, name, *, short_eager=False):
    # Match pytest's JUnit classname convention. Preserve punctuation in parameter IDs.
    cases = []
    files = set()
    selected = read(path)
    if short_eager:
        need(name in ("model-eager", "model-decode-graph"), "unexpected short suite")
        nodes = PARITY_NODES if name == "model-eager" else PARITY_NODES + APPLICATION_NODES
        need(sorted(selected) == sorted(f"{MODEL_FILE}::{node}" for node in nodes), "wrong parity cases")
    for item in selected:
        head, sep, params = item.partition("[")
        source, *classes, case = head.split("::")
        files.add(source)
        cases.append([".".join([source[:-3].replace("/", "."), *classes]), case + sep + params])
    need(files == CASES[name], "wrong collected files")
    # Fixed lower bounds from the scoped suite. New cases must also appear in JUnit.
    minimum = {
        "runtime_cpu": 226,
        "gpu": 17,
        "architecture": 367,
        "model-eager": len(PARITY_NODES) if short_eager else 14,
        "model-decode-graph": 14,
        "witness": 10,
    }
    need(len(cases) >= minimum[name], "truncated collection")
    return sorted(cases)


def junit(path, name, *, short_eager=False):
    root = ET.parse(path)
    cases = root.findall(".//testcase")
    result = sorted([r.get("classname"), r.get("name")] for r in cases)
    need(len({tuple(a) for a in result}) == len(result) > 0, "duplicate/missing cases")
    suites = list(root.iter("testsuite"))
    need(
        sum(int(x.get("tests")) for x in suites) == len(result)
        and all(int(x.get(k)) == 0 for x in suites for k in ("errors", "skipped", "failures")),
        "incomplete suite",
    )
    need(all(r.find(k) is None for r in cases for k in ("failure", "skipped", "error")), "non-passing case")
    need(
        result == collected(path.with_suffix(".collection.json"), name, short_eager=short_eager),
        "incomplete or different collection",
    )
    if name == "witness":
        need(
            len(result) == 10
            and all(
                g == "tests.tiers.architecture.test_attention" and n.startswith("test_mini_attention_rows[")
                for g, n in result
            ),
            "witness coverage",
        )
        for page in (16, 64):
            for keys, query, local in [
                (144, 144, False),
                (832, 1, True),
                (833, 1, True),
                (2049, 17, True),
                (2049, 17, False),
            ]:
                need(
                    sum(
                        n.startswith(f"test_mini_attention_rows[{keys}-{query}-")
                        and n.endswith(f"-{local}-{page}]")
                        for _, n in result
                    )
                    == 1,
                    "witness geometry",
                )
    if name == "architecture":
        need(
            any(n == "test_inkling2_rel_attention[1-False-48-8-16-None-prefill]" for _, n in result)
            and not any(n.startswith("test_mini_attention_rows") for _, n in result),
            "raw prefill coverage",
        )
    if name == "architecture":
        need(sum(n.startswith("test_live_split_boundary[") for _, n in result) == 12, "planner coverage")
    return len(result)


def worker(p, mode, cache=False, method="none", *, response_policy=None):
    d = read(p / "dispatch.json")
    (w,) = d["workers"]
    need(
        w == read(p / "worker-0.json")
        and len(list(p.glob("worker-*.json"))) == 1
        and w["rank"] == 0
        and w["rocr"] == "0",
        "worker count and device",
    )
    need(
        w["method"] == d["method"] == method
        and w["vllm"].split("+")[0] == runtime()["vllm"]
        and "MI210" in w["device_name"]
        and w["formats"] == ["nvfp4"] * 20 + ["mxfp8"] * 4
        and w["visits"] == [1] * 6 + [3] * 12 + [1] * 6
        and w["loop_passes"] == 3
        and w["model"] == "cdna2.mini"
        and w["experts"] == "cdna2_inkling.moe"
        and w["activation"] == "nvfp4/mxfp8"
        and w["kv"] == "bfloat16",
        "worker evidence",
    )
    need(
        d["mode_requested"] == mode and d["prefix_cache"] is cache and d["device_name"] == w["device_name"],
        "mode",
    )
    if method == "none":
        expected = serve_command(
            dict(
                runtime="plugin",
                mode=mode,
                prefix_cache=cache,
                api_validation=p.name.startswith("mini-tp1-cache"),
            ),
            response_policy=response_policy,
        )
        need(read(p / "server-command.json") == expected, "changed server command")
    if mode == "decode-graph":
        need(
            d["graph_replay_verified"] is True
            and d["full_graph_counts"].get("8" if method == "dspark" else "1", 0) > 0,
            "FULL replay",
        )
    cmd = read(p / "server-command.json")
    need(
        cmd[cmd.index("--max-model-len") + 1] == "4096"
        and cmd[cmd.index("--tensor-parallel-size") + 1] == "1"
        and cmd[cmd.index("--max-num-batched-tokens") + 1] == "512"
        and ("--enable-prefix-caching" in cmd) == cache,
        "launch",
    )
    return d


def chunks(data):
    need(
        [r["case"] for r in data] == ["chunked-" + str(len(t)) for t in chunk_probe.prompts()],
        "chunk request set",
    )
    for r, prompt in zip(data, chunk_probe.prompts(), strict=True):
        need(
            r["expected"]["prompt_token_ids"] == r["observed"]["prompt_token_ids"] == prompt,
            "wrong chunk input",
        )
        a, b = r["expected"], r["observed"]
        need(
            r["verdict"] == "pass"
            and a["token_ids"] == b["token_ids"]
            and len(a["token_ids"]) == len(a["logprobs"]) == len(b["logprobs"]) == 1
            and abs(a["logprobs"][0] - b["logprobs"][0]) == r["max_difference"] < 0.1,
            "chunk isolation",
        )
    return max(r["max_difference"] for r in data)


def validate_choice(p, choice, entry):
    raw = read(p / f"choice-{choice}.json")
    frame = mini_frames.summary(raw)
    need(
        dict(frame, contract=mini_frames.CONTRACT) == read(p / f"choice-{choice}-frames.json"),
        "frame receipt",
    )
    count = frame["parsed_calls"]
    need(
        frame["eos"]
        and count == frame["raw_calls"] == entry["count"]
        and entry["choice"] == choice
        and entry["contract"] == mini_frames.CONTRACT
        and entry["raw_finish"]
        == frame["raw_finish"]
        == entry["finish"]
        == mini_frames.expected_finish(choice, count),
        "tool contract",
    )
    if count:
        (call,) = raw["choices"][0]["message"]["tool_calls"]
        need(
            call["type"] == "function"
            and entry["name"] == call["function"]["name"] == "get_helium_symbol"
            and json.loads(call["function"]["arguments"]) == {},
            "function or arguments",
        )
    else:
        need(frame["visible_chars"] > 0 and frame["first_text"] is not None, "no visible answer")


def model(dirs, mode, *, response_policy=None, short_eager=False):
    limited = short_eager and mode == "eager"
    need(len(dirs) == 2, "cache directories")
    for cache in (True, False):
        (p,) = [q for q in dirs if q.name.startswith("mini-tp1-cache" + str(int(cache)) + "-")]
        worker(p, mode, cache, response_policy=response_policy)
        need(
            [r["length"] for r in rows(p / "components.jsonl")] == [130, 1023, 1024, 1025]
            and all(
                r["token_match"] and r["replay"] == r["expected"] and r["score_difference"] < 0.1
                for r in rows(p / "components.jsonl")
            ),
            "cache",
        )
        if limited:
            need(not any(p.glob("effort-*.jsonl")), "unexpected application output")
        else:
            low = rows(p / "effort-none.jsonl")
            need(len(low) == 11 and all(v["verdict"] == "pass" for v in low), "effort controls")
    if not limited:
        application(p)
    return serving_parity(p, mode)


def application(p):
    need(recall.check_suite(rows(p / "effort-low.jsonl")), "application")
    original = rows(p / "effort-low.jsonl")[6]
    frames = mini_frames.summary(read(p / "recall-private.json"))
    need(
        frames == read(p / "recall-frames.json")
        and frames["eos"]
        and not frames["malformed"]
        and frames["reasoning_agrees"]
        and frames["visible_chars"] > 0
        and frames["raw_calls"] == 0
        and frames["generated_sha256"] == original["generated_sha256"]
        and frames["generated"] == original["completion_tokens"],
        "recall frame",
    )


def serving_parity(p, mode):
    for choice in ("auto", "required", "named", "none"):
        entry = read(p / f"choice-{choice}-check.json")
        validate_choice(p, choice, entry)
    greedy = rows(p / "greedy-isolation.jsonl")
    need(len(greedy) == 2, "greedy isolation orders")
    for row, case in zip(greedy, ("A-vs-AB", "A-vs-BA"), strict=True):
        need(
            row["verdict"] == "pass"
            and row["expected"] == greedy[0]["expected"]
            and len(row["expected"]["token_ids"]) == 16
            and row == isolation.compare_continuations(case, row["expected"], row["observed"]),
            "greedy isolation",
        )
    teachers = rows(p / "teacher-isolation.jsonl")
    expected = [
        (geometry, f"{a}-{b}-slot{slot}")
        for geometry in ([65, 65], [65, 1025], [1025, 65])
        for a, b, slot in (*isolation.PAIRS, ("A", "AA", 0), ("B", "BB", 0))
    ]
    need(
        [(r["geometry"], r["case"]) for r in teachers] == expected
        and all(
            r["verdict"] == "pass" and 0 <= r["max_difference"] < 0.10 and r["tolerance"] == 0.10
            for r in teachers
        ),
        "teacher isolation",
    )
    short = read(p / "short.json")
    need(
        short["build_sha256"] == SITE
        and short["mode"] == mode
        and not short["diagnostic"]
        and not short["unsplit"]
        and short["stream_match"]
        and not parity_check.scores(short),
        "short parity",
    )
    return {
        "worst_isolation": chunks(read(p / "chunked-prefill.json")),
        "scores": [x["difference"] for x in short["checks"]],
    }


def draft(base, name, log, *, draft_proof=1):
    p = base / name
    mode = "decode-graph" if name == "graph" else "eager"
    smoke = name == "smoke"
    rep = read(p / "result.json")
    plan = rep["plan"]
    need(
        plan["methods"] == ["none", "dspark"]
        and plan.get("draft_evidence_version", 1) == draft_proof
        and plan["build"] == SITE
        and plan["smoke"] is smoke
        and (plan["blocks"], plan["warmups"]) == ((1, 0) if smoke else (5, 3))
        and (plan["input_tokens"], plan["output_tokens"]) == (1024, 128)
        and plan["image"] == runtime()["stock_image"]
        and plan["revision"] == dspark.REVISION
        and plan["locks"] == {"dspark": MTP}
        and rep["mode"] == mode
        and rep["gates_passed"]
        and rep["greedy_parity"]
        and rep["first_divergences"] == []
        and rep["evidence"] == bench.evidence(p),
        "draft controls",
    )
    order = [v for v in log.splitlines() if v.startswith("Starting ") and " for prompt " in v]
    want = [
        "Starting " + m + " for prompt " + str(i)
        for i in range(1 if smoke else 2)
        for m in (plan["methods"] if not i else reversed(plan["methods"]))
    ]
    need(order == want, "order")
    if name == "graph":
        bench.require_eager(base / "eager", plan)
    if smoke:
        need(rep["paired_decode_speedup"] is None, "smoke cannot claim speed")
    if not smoke:
        bench.verify_complete(p, rep, plan, mode, base / "eager" if name == "graph" else None)
    for i in range(1 if smoke else 2):
        for method in plan["methods"]:
            sub = p / f"{method}-{i}"
            d = worker(sub, mode, False, method)
            bench.verify_dispatch(sub, method)
            trial = read(sub / "trial.json")
            need(
                serve_command(trial) == read(sub / "server-command.json")
                and trial.get("draft_evidence_version", 1) == draft_proof
                and trial["tp"] == 1
                and trial["build_sha256"] == SITE
                and trial["method"] == method,
                "arm launch",
            )
            need(bench.checked_recovery(sub) == bench.checked_recovery(p / f"none-{i}"), "recovery")
            streams = rows(sub / "requests.jsonl")
            need(
                len(streams) == plan["blocks"]
                and bench.compare(rows(p / f"none-{i}/requests.jsonl"), streams)["greedy_parity"],
                "IDs",
            )
            c = read(sub / "counters.json")
            snapshots = [
                bench.metrics((sub / f"{n}.prom").read_text(), method == "dspark")
                for n in ("before", "after")
            ]
            need(c == bench.delta(*snapshots, plan["blocks"], method == "dspark"), "counter receipts")
            if method == "dspark":
                need(
                    spec_args(trial)["num_speculative_tokens"] == 7
                    and c["steps"] > 0
                    and 0 < c["accepted"] <= c["verified"] <= c["proposed"] <= 7 * c["steps"]
                    and sum(c[f"pos{j}"] for j in range(7)) == c["accepted"],
                    "counters",
                )
                need(
                    read(sub / "draft-verification.json")
                    == draft_evidence.verify_versioned(
                        sub, d["start_id"], mode, plan["blocks"], plan["warmups"], c["steps"], 8,
                        version=draft_proof,
                    ),
                    "phase paths",
                )
    return {"paired_ratio": None if smoke else rep["paired_decode_speedup"]}


def check(name, base, newdirs, log, *, response_policy=None, draft_proof=1, short_eager=False):
    if name in CASES or name == "witness":
        if short_eager and name == "model-eager":
            prior = read(base / "status.json")["model-decode-graph"]
            need(prior["state"] == "pass" and type(prior["code"]) is int and prior["code"] == 0
                 and prior["detail"]["count"] == 14
                 and junit(base / "model-decode-graph.xml", "model-decode-graph", short_eager=True) == 14,
                 "short eager requires the complete graph suite")
        count = junit(base / (name + ".xml"), name, short_eager=short_eager)
        detail = (model(newdirs, name[6:], response_policy=response_policy, short_eager=short_eager)
                  if name.startswith("model-") else {})
        return dict(count=count, **detail)
    if name == "register":
        probes = []
        for line in re.finditer(r"(?m)^\s*(?=\{)", log):
            try:
                item = json.JSONDecoder().raw_decode(log[line.end() :])[0]
            except ValueError:
                continue
            if isinstance(item, dict) and "parsed_profiles" in item:
                probes.append(item)
        (probe,) = probes
        need(
            probe["vllm"].split("+")[0] == runtime()["vllm"]
            and probe["models"] == ARCHITECTURES
            and probe["quantization"] == METHOD,
            "plugin",
        )
        need(
            {r["mode"] for r in probe["parsed_profiles"] if r["method"] == "dspark"}
            == {"eager", "decode-graph"},
            "DSpark parsing",
        )
        need(
            {(r["mode"], r["prefix_cache"]) for r in probe["parsed_profiles"] if r["method"] == "none"}
            >= {("eager", False), ("eager", True), ("decode-graph", False)},
            "ordinary profiles",
        )
        return {"vllm": probe["vllm"]}
    if name in ("smoke", "eager", "graph"):
        return draft(base, name, log, draft_proof=draft_proof)
    folder = name.removesuffix("-check")
    p = base / folder
    mode = "decode-graph" if folder == "trace-graph" else "eager"
    cfg = read(p / "config.json")
    worker(p, mode)
    need(
        cfg["mode"] == mode
        and cfg["tp"] == 1
        and not cfg["prefix_cache"]
        and cfg["build_sha256"] == SITE
        and cfg["unsplit"] == (folder == "trace-unsplit"),
        "configuration",
    )
    if name == "chunked":
        steps = rows(p / "steps.jsonl")
        for mixed in (True, False):
            chunk_probe.validate_steps(
                [r for r in steps if r["mixed"] == mixed],
                {digest(t): len(t) for t in chunk_probe.prompts()},
                chunk_probe.order(),
            )
        need(cfg["chunk_budget"] == 512 and all(len(v["paths"]) == 48 for v in steps), "chunk dispatch")
        return {"worst_isolation": chunks(read(p / "chunked.json"))}
    first = layer_probe.summarise(rows(p / "layers.jsonl"))
    bad = parity_check.scores(read(p / "result.json"))
    need(first == read(p / "first.json"), "layer receipts")
    details = {(v["layer"], v["stage"]) for v in rows(p / "detail.jsonl")}
    need(
        {
            (i, k)
            for i in (0, 5)
            for k in ("q", "gate", "sinks", "key", "value", "relative_bias", "gated_output")
        }
        | {(5, "history_1")}
        <= details,
        "attention and convolution receipts",
    )
    for prefix in ("split", "split5"):
        partials = read(p / (prefix + "-differences.json"))
        need(
            set(partials) == {"partial", "log2_lse"} and all(len(v) == 15 for v in partials.values()),
            "partial evidence",
        )
    if name.endswith("-check"):
        row = read(p / "parity.json")
        fixed = row["fixed_input_changes"]
        history = row["convolution_history"]
        need(
            history["cache_misses"] == {"decode": [0] * 4, "teacher": [0] * 4}
            and set(history["positions"]) == {"2", "5", "6"}
            and all(v["replay_misses"] == [0, 0] for v in history["positions"].values()),
            "convolution history",
        )
        need(
            row["first"] == first
            and row["partial_changes"]
            == {str(i): read(p / f"{tag}-differences.json") for i, tag in ((0, "split"), (5, "split5"))}
            and not any(any(v) for obj in row["partial_changes"].values() for v in obj.values()),
            "changed partials",
        )
        need(
            row["build"] == SITE
            and row["passed"]
            and row["fixed_input_match"]
            and row["exact_live_partials"]
            and not bad
            and not row["score_failures"]
            and set(fixed)
            == {f"{i}-{s}-{j}" for i in (0, 5) for s in ("decode", "teacher") for j in (2, 5, 6)}
            and all(
                set(v) == {"teacher_1", "teacher_144", "decode_1", "decode_13", "decode_17"}
                and not any(v.values())
                for v in fixed.values()
            ),
            "fixed replay",
        )
    return {"score_failures": bad, "first": {i: first[i] for i in ("2", "5", "6")}}
