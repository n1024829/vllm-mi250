"""Mini TP1 startup probes and offline comparisons. No requests or provider calls."""
import inspect
import json
from pathlib import Path
import re
import time

from cdna2.io import digest, read, save


FOUR = (1, 2, 3, 4)
EIGHT = tuple(range(1, 9))
# Slots, capture request counts, DSpark. Prioritise the matched pair.
CASES = {
    "four": (4, FOUR, True),
    "eight": (8, EIGHT, True),
    "capped": (8, FOUR, True),
    "widest": (8, (8,), True),
    "sparse": (8, (1, 2, 4, 8), True),
    "eager": (8, (), True),
    "ordinary4": (4, FOUR, False),
    "ordinary8": (8, EIGHT, False),
}
START_SECONDS = 540
GIB = 1 << 30


def install_graph_probe(directory):
    """Copied into the isolated worker. Only instrument final FULL captures."""
    import torch
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    original = GPUModelRunner.capture_model
    warm = Worker._compile_or_warm_up_model
    record = dict(capture_bytes=0, profile_bytes=None, graphs=[])

    def sample():
        torch.cuda.synchronize()
        return [torch.cuda.mem_get_info()[0], torch.cuda.memory_allocated(),
                torch.cuda.memory_reserved()]

    def capture(runner, *, profile_only=False):
        if profile_only:
            size = original(runner, profile_only=True)
            record["profile_bytes"] = size
            return size

        # The pinned manager synchronises around each FULL graph and appends
        # free_before - free_after, excluding the preceding eager warmup.
        previous = CudaGraphManager.capture
        pools = []

        def observe(manager, *args, **kwargs):
            if manager._capture_mem_samples is not None or manager.graphs:
                raise ValueError("Unexpected capture state")
            if manager.pool is None or manager.vllm_config.use_cumem_cudagraph_pool:
                raise ValueError("Unknown pool routing")
            if manager.pool not in pools:
                pools.append(manager.pool)
            role = "target" if manager is runner.cudagraph_manager else "draft"
            samples = []
            manager._capture_mem_samples = samples
            before = sample()
            try:
                result = previous(manager, *args, **kwargs)
            finally:
                manager._capture_mem_samples = None
                save(directory/"progress.json", dict(role=role, finished=len(manager.graphs)))
            shapes = [[desc.num_reqs, desc.num_tokens, delta]
                      for desc, delta in zip(manager.graphs, samples, strict=True)]
            record["graphs"].append(dict(role=role, pool=pools.index(manager.pool),
                                         before=before, after=sample(), shapes=shapes))
            return result

        CudaGraphManager.capture = observe
        try:
            size = original(runner)
        finally:
            CudaGraphManager.capture = previous
        record["capture_bytes"] = size
        return size

    def measured(worker):
        result = warm(worker)
        record.update(estimate_bytes=worker.cudagraph_memory_estimate,
                      weights_bytes=int(worker.model_runner.model_memory_usage),
                      budget_bytes=worker.requested_memory,
                      kv_budget_bytes=worker.available_kv_cache_memory_bytes,
                      transient_bytes=worker.peak_activation_memory-worker.cudagraph_memory_estimate,
                      ready=sample())
        save(directory/"graph-memory.json", record)
        return result

    GPUModelRunner.capture_model = capture
    Worker._compile_or_warm_up_model = measured


def settings(parent, dest, case):
    """Derive private startup-only wheels from the pinned study's two sites."""
    from cdna2.runtime import verified_site
    from scripts.prefill_stage import wheel_payload, write_wheel

    slots, sizes, draft = CASES[case]
    site = Path(parent["site"])
    if verified_site(site) != parent["site_sha256"] or parent["length"] != 4096:
        raise ValueError("Wrong short parent")
    if not draft:
        site = site.parents[1]/"control/site"
        verified_site(site)
    changes = {}

    def patch(name, old, new, extra=""):
        source = (site/name).read_text(encoding="utf8")
        if source.count(old) != 1:
            raise ValueError("Unexpected worker source")
        source = source.replace(old, new) + extra
        compile(source, name, "exec")
        changes[name] = source.encode()

    patch("cdna2/mini.py", "        quant = vllm_config.quant_config",
          '        install_graph_probe(Path(os.environ["CDNA2_EVIDENCE_DIR"]))\n'
          "        quant = vllm_config.quant_config", "\n\n"+inspect.getsource(install_graph_probe))
    argv, env = list(parent["argv"]), dict(parent["env"])
    argv[argv.index("--max-num-seqs")+1] = str(slots)
    if draft:
        # Use the same packed kernel at *all* eligible widths, including 40..64.
        patch("cdna2/mini_kv_dspark.py", "sched.max_num_seqs != 4",
              f"sched.max_num_seqs != {slots}", f"\nWIDTHS = {tuple(8*n for n in EIGHT)!r}\n")
        ops = "cdna2_inkling/ops/cdna2.py"
        dispatch, = [line for line in (site/ops).read_text().splitlines()
                     if line.startswith("verifier_launches = dispatch.Dispatch(")]
        patch(ops, dispatch, f"verifier_launches = dispatch.Dispatch({table()!r})")
    else:
        index = argv.index("--speculative-config")
        del argv[index:index+2]
        del env["CDNA2_MINI_KV_DSPARK"]
    index = argv.index("--compilation-config")
    if sizes:
        config = json.loads(argv[index+1])
        config["decode_cudagraph_capture_request_sizes"] = sizes
        argv[index+1] = json.dumps(config)
    else:
        argv[index:index+2] = ["--enforce-eager"]
        argv.remove("--cudagraph-metrics")
    files = wheel_payload(site.parent, changes)
    write_wheel(site.parent, dest, files, diagnostic_only=True)
    if any((dest/"site"/name).read_bytes() != data for name, data in files.items()):
        raise ValueError("Graph probe build drift")
    return dict(parent, argv=argv, env=env, site=str(dest/"site"),
                site_sha256=verified_site(dest/"site"), diagnostic_only=True)


def table():
    return dict(expert={f"{8*n}/nvfp4": "packed_both" for n in EIGHT}, linear={})


def check(case, row):
    """Validate and allowlist the CPU export. All memory counters are bytes."""
    slots, sizes, draft = CASES[case]

    def number(n, low=0, high=64*GIB):
        if type(n) is not int or not low <= n <= high:
            raise ValueError("Invalid memory counter")
        return n

    def snapshot(values):
        free, allocated, reserved = values
        return [number(free), number(allocated), number(reserved, allocated)]

    data = {k: number(row[k], 1) for k in ("weights_bytes", "budget_bytes", "kv_budget_bytes",
                                          "peak_bytes", "kv_tokens")}
    data.update(slots=slots, dspark=draft, ready=snapshot(row["ready"]), graphs=[],
                transient_bytes=number(row["transient_bytes"]), estimate_bytes=number(row["estimate_bytes"]),
                capture_bytes=number(row["capture_bytes"], int(bool(sizes))),
                profile_bytes=None if row["profile_bytes"] is None else number(row["profile_bytes"], -64*GIB))
    if (data["kv_tokens"] < 4096 or data["kv_budget_bytes"] >= data["budget_bytes"]
            or not sizes and (data["capture_bytes"] or data["estimate_bytes"] or data["profile_bytes"] is not None)):
        raise ValueError("Inconsistent capacity or eager evidence")
    roles = (["target", "draft"] if draft else ["target"]) if sizes else []
    for role, group in zip(roles, row["graphs"], strict=True):
        shapes = [[number(n), number(width), number(delta, -64*GIB)] for n, width, delta in group["shapes"]]
        if group["role"] != role or [s[:2] for s in shapes] != [
                [n, n*(8 if draft else 1)] for n in reversed(sizes)]:
            raise ValueError("Incomplete or changed FULL capture shapes")
        data["graphs"].append(dict(role=role, pool=number(group["pool"], 0, int(role == "draft")),
                                   before=snapshot(group["before"]), after=snapshot(group["after"]),
                                   shapes=shapes))
    return data


def startup(driver, cfg, folder, case, formats):
    from cdna2 import dspark, serve
    from scripts.mini_dspark_bench import initialize
    from scripts.mini_kv_plan import check_worker

    slots, sizes, draft = CASES[case]
    if draft:
        initialize(folder, cfg)
        save(folder/"verifier-enable.json", dict(table=digest(table())))
    else:
        folder.mkdir()
    driver.directory, driver.settings = folder, cfg
    try:
        driver.open()
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        scheduler, model = info["scheduler_config"], info["model_config"]
        worker = read(folder/"worker-0.json")
        check_worker(worker, "control", cfg["site_sha256"], formats, method="dspark" if draft else "none")
        if ("MI210" not in worker["device_name"] or worker["rocr"] != "0"
                or len(list(folder.glob("worker-*.json"))) != 1
                or info["parallel_config"]["world_size"] != 1 or scheduler["max_num_seqs"] != slots
                or scheduler["max_num_batched_tokens"] != 512 or model["max_model_len"] != 4096
                or model["enforce_eager"] != (not sizes) or info["cache_config"]["enable_prefix_caching"]
                or draft and read(folder/"draft.json") != dspark.expected_dispatch(None)):
            raise ValueError("Unexpected graph probe worker")
        row = read(folder/"graph-memory.json")
        row.update(kv_tokens=info["cache_config"]["kv_cache_size_tokens"], peak_bytes=driver.peak())
        return check(case, row)
    finally:
        driver.close()


def run(plan, inputs, root, deadline, identities):
    """Within the same supervised container, only after the long server closes."""
    from cdna2 import telemetry
    from cdna2.precision import expert_formats
    from scripts.mini_study_device import Device

    root.mkdir()
    driver = Device(read(inputs), plan["servers"])
    formats = expert_formats(read("/model/hf_quant_config.json"), 24)
    parent = plan["servers"]["short"]["bf16/greedy"]
    for case in CASES:
        try:
            if time.time()+START_SECONDS+90 > deadline:
                save(root/"stop.json", dict(case=case, reason="budget"))
                return
            with driver.limit(time.time()+START_SECONDS):
                for _ in range(20):
                    device, = telemetry.snapshot()["hbm_devices"]
                    if device["used_bytes"] < GIB and device["busy_percent"] == 0:
                        break
                    time.sleep(1)
                else:
                    raise ValueError("Device not idle")
                cfg = settings(parent, root/(case+"-build"), case)
                if cfg["site_sha256"] != identities[case]:
                    raise ValueError("Probe identity mismatch")
                data = startup(driver, cfg, root/case, case, formats)
                save(root/(case+".json"), data)
        except Exception as exc:
            save(root/"stop.json", dict(case=case, reason="timeout" if isinstance(exc, TimeoutError) else "failed"))
            return


def collect(base):
    """Include long-run rounded log readings even on an early cache failure."""
    root = base.parent/"graph-memory"
    server = base/"server"
    result = dict(version=1, timing_eligible=False, cases={}, long_capture_log_gib=[])
    log = server/"server.log"
    if log.exists():
        with log.open(encoding="utf8", errors="replace") as f:
            for line in f:
                match = re.search(r"Graph capturing finished in \d+ secs, took (-?\d{1,3}\.\d\d) GiB", line)
                if match and len(result["long_capture_log_gib"]) < 4:
                    result["long_capture_log_gib"].append(float(match[1]))
    for name in CASES:
        path = root/(name+".json")
        if not path.exists():
            stop = read(root/"stop.json") if (root/"stop.json").exists() else {}
            reason = stop.get("reason")
            result["stop"] = dict(case=name, reason=reason if stop.get("case") == name
                                  and reason in ("budget", "timeout", "failed") else "unavailable")
            log = root/name/"server.log"
            if log.exists():
                with log.open(encoding="utf8", errors="replace") as f:
                    result["stop"]["oom_in_log"] = any(re.search(
                        r"OutOfMemoryError|(?:HIP|CUDA) out of memory", line, re.I) for line in f)
            progress = root/name/"progress.json"
            if progress.exists():
                last = read(progress)
                n = last.get("finished")
                if last.get("role") in ("target", "draft") and type(n) is int and 0 <= n <= 8:
                    result["stop"].update(last_manager=last["role"], finished=n)
            break
        result["cases"][name] = check(name, read(path))
    return result


def compare(report):
    """Paired differences only, with signed residuals for warmup and pool reuse."""
    if report["version"] != 1 or report["timing_eligible"] is not False:
        raise ValueError("Wrong diagnostic")
    rows = {name: check(name, row) for name, row in report["cases"].items()}
    summary = {}
    for name, row in rows.items():
        costs = {g["role"]: sum(s[2] for s in g["shapes"]) for g in row["graphs"]}
        summary[name] = dict(capture_bytes=row["capture_bytes"], kv_tokens=row["kv_tokens"],
                             estimate_error_bytes=row["estimate_bytes"]-row["capture_bytes"],
                             full_deltas_bytes=costs, residual_bytes=row["capture_bytes"]-sum(costs.values()))
    pairs = {}
    for a, b in (("four", "eight"), ("four", "capped"), ("capped", "eight"), ("widest", "eight"),
                 ("sparse", "eight"), ("eager", "eight"), ("ordinary4", "ordinary8"), ("ordinary8", "eight")):
        if a in rows and b in rows:
            pairs[b+" minus "+a] = {k: rows[b][k]-rows[a][k] for k in
                                    ("capture_bytes", "kv_budget_bytes", "kv_tokens", "peak_bytes")}
    return dict(cases=summary, differences=pairs, missing=sorted(CASES.keys()-rows.keys()))


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("compact", type=Path)
    print(json.dumps(compare(read(cli.parse_args().compact)["graph_memory"]), indent=2))
