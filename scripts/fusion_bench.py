"""Read-only Mini fusion benchmark gate and synthetic rehearsal. Never starts a server."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from cdna2 import bench, fusion, profile, qualification, serve
from cdna2.io import read, rows, sha
from cdna2.models import MINI, models
from cdna2.runtime import runtime

ARMS = ("A", "B")
MODES = ("eager", "decode-graph")
TOKENS = (1, 8, 15, 16, 17, 65, 128)
KERNELS = {"A": "_mini_prepare", "B": "_mini_sum8", "activation": "_mini_activate"}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def worker(directory, variant, identity, mode="decode-graph", cache=False, traced=False):
    d = read(directory / "dispatch.json")
    w, = d["workers"]
    require(w == read(directory / "worker-0.json") and w["rank"] == 0 and w["rocr"] == "0"
            and w["method"] == d["method"] == "none" and w["vllm"].split("+")[0] == runtime()["vllm"]
            and "MI210" in w["device_name"] == d["device_name"]
            and w["model"] == "cdna2.mini" and w["experts"] == "cdna2_inkling.moe"
            and w["formats"] == ["nvfp4"] * 20 + ["mxfp8"] * 4 and w["loop_passes"] == 3
            and w["visits"] == [1]*6 + [3]*12 + [1]*6 and w["kv"] == "bfloat16"
            and w["site_sha256"] == identity and w["mini_fusion"] == (None if variant == "control" else variant)
            and w["fusion_enabled"] is (variant != "control")
            and d["mode_requested"] == mode and d["prefix_cache"] is cache, "wrong worker or build")
    command = read(directory / "server-command.json")
    expected = serve.serve_command(dict(runtime="plugin", mode=mode, prefix_cache=cache,
                                        api_validation=directory.name.startswith("mini-tp1-cache")))
    if traced:
        require(command[-2] == "--profiler-config", "missing separate profile")
        command = command[:-2]
    require(command == expected, "changed serving flags or profiler in timing run")
    if mode == "decode-graph":
        require(d["graph_replay_verified"] is True and d["full_graph_counts"]["1"] > 0, "missing FULL replay")
    return d


def validate_trace(data, variant):
    require((data["input_tokens"], data["output_tokens"], data["repeats"]) == (1024, 128, 5), "profile workload")
    for phase, steps, tokens, launches in (("decode", 127, 127, 127), ("prefill", 2, 1024, 0)):
        record = data["phases"][phase]
        require(record["scheduled_tokens"] == tokens and record["graph_launches"] ==
                record["scheduled_replays"] == launches and len(record["scheduled_steps"]) == steps
                and all(s == {"tokens": tokens // steps, "launches": int(phase == "decode")}
                        for s in record["scheduled_steps"]), "profile replay or shape")
        expected = {"_grouped_mm": 2, "_quantize_rows": 1 if variant == "A" else 2,
                    **{v: int(variant == k) for k, v in KERNELS.items()}}
        for name, count in expected.items():
            found = sum(r["calls"] for r in record["kernels"] if r["name"].removesuffix(".kd") == name)
            require(found == count * 48 * steps, f"{phase} missing/unexpected dispatch {name}")


def validate_probe(probe, variant, identity):
    require(probe["build_sha256"] == identity and probe["arm"] == variant and "MI210" in probe["device"]
            and probe["vllm"].split("+")[0] == runtime()["vllm"], "wrong intermediate build")
    expected = [dict(format=fmt, tokens=t, eager=True, replay=True, isolation=True,
                     exact=sorted(["pairs", "activation", "operand", "down", "sum"] +
                                  (["maximum"] if fmt == "nvfp4" else [])))
                for fmt in ("nvfp4", "mxfp8") for t in TOKENS]
    require(probe["cases"] == expected, "incomplete live intermediate or isolation checks")


TIER_FILES = {
    "runtime_cpu": ("compiler", "inkling_parser", "inkling_renderer", "loop_config", "processing"),
    "gpu": ("device", "nv_quantize", "review_gpu"),
    "architecture": ("attention", "cdna2", "cdna2_prodshape", "core_ops", "m_independent", "moe", "tiny_model"),
}


def junit(path, tier="model"):
    suite = ET.parse(path)
    cases = suite.findall(".//testcase")
    found = [(c.attrib["classname"], c.attrib["name"]) for c in cases]
    selected = []
    for node in read(path.with_suffix(".collection.json")):
        main, sep, suffix = node.partition("[")
        file, *cls, name = main.split("::")
        selected.append((".".join([file[:-3].replace("/", "."), *cls]), name + sep + suffix))
    require(sorted(found) == sorted(selected) and len(set(found)) == len(found) > 0
            and all(c.find(tag) is None for c in cases for tag in ("error", "skipped", "failure"))
            and sum(int(s.get("tests")) for s in suite.iter("testsuite")) == len(found)
            and all(int(s.get(k)) == 0 for s in suite.iter("testsuite") for k in ("skipped", "failures", "errors")),
            "incomplete, skipped or failed Mini suite")
    if tier == "model":
        require(set(found) == model_cases(), "missing ordinary Mini model prerequisite")
    else:
        require({n.split("::")[0] for n in read(path.with_suffix(".collection.json"))} ==
                {f"tests/tiers/{tier}/test_{f}.py" for f in TIER_FILES[tier]}, "incomplete " + tier)
        if tier == "architecture":
            require(len(found) >= 377 and sum(n.startswith("test_live_split_boundary[") for _, n in found) == 12
                    and sum(n.startswith("test_mini_attention_rows[") for _, n in found) == 10,
                    "missing Mini architecture witnesses")


def model_cases():
    common = ("test_lower_effort_application", "test_cache_replay_suffix_and_reset")
    base = "tests.tiers.model.test_serving."
    return {(base + c, n) for c in ("TestMini", "TestMiniPrefixCache") for n in common} | {
        (base + "TestMini", n) for n in (
            "test_reviewed_scores", "test_chat_tool_and_json", "test_decode_matches_teacher_prefill_and_stream",
            "test_batch_isolation", "test_chunked_prefill_single_vs_batch",
            "test_checkpoint_tokenizer_payload_framing", "test_application_prompts",
            *(f"test_tool_choice[{v}]" for v in ("required", "named", "auto", "none")))}


def prerequisites(root, arm, identity, reference):
    for tier in TIER_FILES:
        junit(root / f"{tier}.xml", tier)
    validate_probe(read(root / "probe/probe.json"), arm, identity)
    reviewed = qualification.oracle.reviewed(read(reference))
    for mode in MODES:
        folder = root / mode
        junit(folder / "model.xml")
        for cache in (False, True):
            site, = folder.glob(f"mini-tp1-cache{int(cache)}-*")
            d = worker(site, arm, identity, mode, cache)
            if not cache:
                scores, short = read(site / "reference.json"), read(site / "short.json")
                require(qualification.short(short) and short["mode"] == mode and short["build_sha256"] == identity
                        and short["device"] == d["device_name"] and scores["scores_sha256"] == sha(reference)
                        and qualification.scores(reviewed, scores["checks"]), "short or calibrated scores")
    p = root / "profile"
    worker(p, arm, identity, traced=True)
    require(read(p / "config.json")["build_sha256"] == identity, "wrong profile build")
    validate_trace(profile.analyse(p), arm)


def peaks(root, bus):
    values = []
    for i in range(2):
        samples = rows(root / f"hbm-{i}.jsonl")
        require(len(samples) >= 2 and all(a["t"] < b["t"] for a, b in zip(samples, samples[1:])),
                "incomplete HBM samples")
        for sample in samples:
            device, = [d for d in sample["hbm_devices"] if d["bus"] == bus]
            value = device["used_bytes"]
            require(type(value) is int and value > 0, "invalid peak HBM")
            values.append(value)
    return max(values)


def comparison(paths, arm, identities, bus):
    starts, memory, windows = set(), [], {}
    for directory, name, identity in zip(paths, ("control", arm), identities, strict=True):
        cfg = read(directory / "config.json")
        require(cfg["build_sha256"] == identity and cfg["mode"] == "decode-graph" and cfg["tp"] == 1
                and cfg["model"] == MINI and cfg["revision"] == models()[MINI]["revision"]
                and cfg["image"] == runtime()["stock_image"] and cfg["prefix_cache"] is False
                and cfg["full_matrix"] is True and not cfg.get("concurrent_users"), "mismatched timing build")
        for i in range(2):
            d = worker(directory / f"engine-{i}", name, identity)
            require(d["start_id"] and d["start_id"] not in starts, "reused engine")
            starts.add(d["start_id"])
            sample = rows(directory.parent / f"hbm-{i}.jsonl")
            require(len(sample) >= 2, "missing start telemetry")
            windows[name, i] = (sample[0]["t"], sample[-1]["t"])
            engine = directory / f"engine-{i}"
            streams = rows(engine / "warmups.jsonl") + rows(engine / "requests.jsonl")
            require(len(streams) == 8 and all(r["output_token_ids"] == streams[0]["output_token_ids"]
                                              for r in streams), "changed greedy results within start")
        memory.append(peaks(directory.parent, bus))
    ordered = [windows[name, i] for i, names in enumerate((("control", arm), (arm, "control"))) for name in names]
    require(all(a[1] < b[0] for a, b in zip(ordered, ordered[1:])), "missing or overlapping AB/BA order")
    result = bench.compare(*paths, fusion_pair=(arm, identities))
    require(qualification.performance(result, memory), "outputs, gain, confidence, TTFT or HBM")
    result.update(peak_hbm_bytes=memory, qualified=False)
    return result


def review(builds, arm, bundle):
    require(arm in ARMS and not bundle.get("synthetic"), "expected live isolated comparison")
    paths, identities = [], []
    for label, variant in (("control", "control"), ("candidate", arm)):
        entry = bundle[label]
        site = builds / variant / "site"
        require(Path(entry["site"]).resolve() == site.resolve(), "wrong bundle site")
        identity = fusion.verify(site, variant, builds / "control/site")
        path = Path(entry["run"])
        require(not (path.parent / "SYNTHETIC").exists(), "dry run cannot qualify")
        prerequisites(path.parent, variant, identity, Path(bundle["reference_scores"]))
        require(read(entry["review"])["peak_hbm_bytes"] == peaks(path.parent, bundle["bus"]), "wrong reviewed peak")
        paths.append(path)
        identities.append(identity)
    result = comparison(paths, arm, identities, bundle["bus"])
    audit = qualification.review(bundle, fusion_pair=(arm, identities))
    require(not audit["missing"], audit["missing"])
    return dict(result, review=audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("arm", choices=ARMS)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("verify")
    check = commands.add_parser("prerequisites")
    check.add_argument("root", type=Path)
    check.add_argument("reference", type=Path)
    final = commands.add_parser("review")
    final.add_argument("bundle", type=Path)
    args = cli.parse_args()
    if args.action == "review":
        print(json.dumps(review(args.builds, args.arm, read(args.bundle)), indent=2))
    else:
        for name in ("control", args.arm):
            identity = fusion.verify(args.builds / name / "site", name, args.builds / "control/site")
            if args.action == "prerequisites":
                prerequisites(args.root / name, name, identity, args.reference)
            print(name, identity, args.action, "passed")
