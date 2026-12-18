"""Matched 256K readers. Only a separately authorised supervisor may supply a device."""
import json
import math
from pathlib import Path
import time
import urllib.request

from cdna2 import dspark_observe as obs, serve
from cdna2.io import append, digest, read, save, sha
from cdna2.runtime import verified_site
from scripts import dspark_device, dspark_pair, mini_dspark_bench as bench, mini_headroom, mini_load as load
from scripts.dspark_pair import require
from scripts.mi210 import reader_report as report
from scripts.mi210.reader_sites import ARMS
from scripts.mini_study import BASE, LIMITS, RESERVE
from scripts.mini_study_driver import replay_counts


def matrix(order):
    require(type(order) is int and order in (0, 1), "Invalid reader order")
    for j, seed in enumerate((121705, 121706)):
        ids = list(range(1+4*j, 5+4*j))
        for n in ((1, 4) if j == order else (4, 1)):
            for i in range(0, 4, n):
                yield "matched", seed, ids[i:i+n]
    for mode in (("grouped", "refill") if not order else ("refill", "grouped")):
        yield mode, 181223, list(range(16))
    for n in (1, 4):
        yield "profile", 181224, list(range(9, 9+n))


def items_for(inputs, indices):
    items = [dict(input_ids=inputs["history"]+inputs["turns"][i][-32:], max_tokens=256) for i in indices]
    require(all(len(x["input_ids"]) == 262176 for x in items)
            and len({x["input_ids"][262144] for x in items}) == len(items), "Wrong shared suffixes")
    return items


def fetch(item, seed):
    body = bench.request(item, seed, fixed=True)
    req = urllib.request.Request(serve.ADDRESS+"/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as stream:
        return dspark_device.parse(stream, start, record_events=True, report_cache=True)


def queued(driver, items, seed, grouped):
    directory = driver.directory
    phase = f"measured-{driver.index}"
    driver.index += 1
    start = read(directory/obs.MARKER)["start_id"]
    dspark_pair.mark(directory, start, phase)
    before = driver.snapshot(phase+"-before")
    if driver.synthetic:
        streams = driver.fake_queue(items, seed, grouped)
    else:
        streams = load.pump(items, 4, lambda item, index: fetch(item, seed), grouped=grouped)
    obs.wait_for_returns(directory, phase, native_size=16)
    after = driver.snapshot(phase+"-after")
    for item, stream in zip(items, streams, strict=True):
        load.validate(item, stream, True)
        require(stream["cached_tokens"] == 262144, "Queue lost shared history")
    proof = bench.verify_streams(directory, start, phase, items, streams, seed, hits=262144,
                                 clients=4, headroom=True)
    proof["load"] = load.summarize(streams, 4, grouped=grouped)
    proof["counters"] = dspark_pair.delta(before, after, len(items), True)
    save(directory/(phase+"-clock.json"), [
        dict(prompt=digest(r["prompt_token_ids"]), start=r["start"], first=r["first"], last=r["last"],
             end=r["end"], hits=r["cached_tokens"], tokens=r["completion_tokens"], timeline=r["timeline"])
        for r in streams])
    return proof


def settings(base, sites, arm, plan):
    path = sites/arm/"site"
    require(arm in ARMS and verified_site(path) == plan["sites"][arm]
            and base["site_sha256"] == plan["parent"] and base["length"] == 262912, "Wrong reader site")
    argv = base["argv"].copy()
    argv[argv.index("--max-model-len")+1] = str(mini_headroom.WINDOW)
    return dict(base, site=str(path), site_sha256=plan["sites"][arm],
                length=mini_headroom.WINDOW, diagnostic_only=True, chunk_probe=True, argv=argv)


def run(driver, sites, plan, arm, order, out, end, *, clock=time.time):
    deadline = clock()+LIMITS["long"]
    require(math.isfinite(end) and deadline <= end-RESERVE, "Insufficient long reserve")
    specs = list(matrix(order))
    original = driver.plans
    cfg = settings(original["long"][BASE], sites, arm, plan)
    out.mkdir(parents=True)
    directory = out/"server"
    batches = []
    with driver.limit(deadline):
        try:
            driver.plans = {"long": {BASE: cfg}}
            driver.start(BASE, True, directory)
            summary = driver.shared(out)
            warm, = summary["warm_512"]["requests"]
            require(driver.index == 8 and warm["tokens"] == 256 and warm["finish"] == "length"
                    and summary["warm_512"]["expected_hits"] == 262144, "Wrong warm turn")
            mark = driver.offset()
            for index, (kind, seed, ids) in enumerate(specs, 8):
                require(driver.index == index and clock() < deadline, "Expired or misordered phase")
                items = items_for(driver.inputs, ids)
                if kind in ("grouped", "refill"):
                    proof = queued(driver, items, seed, kind == "grouped")
                else:
                    proof = driver.measure(items, seed, hits=262144)
                proof.update(kind=kind, indices=ids)
                report.check_batch(proof, index, (kind, seed, ids), [digest(x["input_ids"]) for x in items])
                batches.append(proof)
                append(out/"batches.jsonl", proof)
                if index == 19:
                    save(out/"timing.private.json", dict(batches=batches, peak=driver.peak(),
                                                         synthetic=driver.synthetic, diagnostic_only=True))
            counts = replay_counts(driver.graph_log(mark), batches)
            if driver.synthetic:
                driver.mock_receipts(arm, batches)
            else:
                driver.check_dispatch(directory, cfg)
            summary.update(arm=arm, order=order, site=cfg["site_sha256"], plan=digest(plan),
                           synthetic=driver.synthetic, diagnostic_only=True, batches=batches,
                           graphs=counts, peak=driver.peak(), retrieval=read(out/"retrieval.json"))
            summary["clocks"] = report.clocks(directory, batches)
            summary["profiles"] = report.profiles(directory, arm)
            summary["evidence"] = report.fingerprints(directory)
            require(0 < summary["peak"] <= 64*2**30 and clock() < deadline, "HBM or deadline failure")
        except BaseException as exc:
            save(out/"failure.json", dict(phase=driver.index, error=type(exc).__name__))
            raise
        finally:
            driver.plans = original
            driver.close()
    save(out/"reader.private.json", summary)
    save(out/"receipt.json", dict(sha256=sha(out/"reader.private.json"), plan=digest(plan)))
    return summary


def supervised(inputs, out, *, manifest, end, arm, order):
    """Entry for one external supervisor launch. No automatic device selection or rental."""
    import os
    from importlib.metadata import version
    from cdna2.models import ROOT
    from scripts import mini_study_device as device
    from scripts.mi210 import reader_package
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0"
            and Path.cwd().resolve() == ROOT and not out.exists() and arm in ARMS
            and math.isfinite(end) and end-time.time() >= LIMITS["long"]+RESERVE, "Wrong host or allowance")
    plan = reader_package.verify(manifest)
    device.check_version()
    import triton
    require(triton.__version__ == "3.8.0" and version("triton") == "3.8.0+git669b31ac.rocm10.1.0",
            "Unexpected ROCm compiler")
    model = Path("/model")
    require(not device.checkpoint_check(model, hash_weights=True) and
            device.dspark.verify_draft(Path("/mtp")) == plan["base"]["draft"], "Changed weights")
    driver = device.Device(read(inputs), plan["base"]["servers"])
    driver.formats = device.expert_formats(read(model/"hf_quant_config.json"), 24)
    result = run(driver, ROOT/"readers", plan, arm, order, out, end)
    reader_package.verify(manifest)
    return result
