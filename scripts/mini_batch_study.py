"""Package and rehearse a four-slot Mini study. Only supervised() can launch a server."""
import argparse
from itertools import chain
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from cdna2 import dspark, serve
from cdna2.io import canonical, digest, read, rows, save, sha
from cdna2.models import ROOT
from cdna2.runtime import runtime
from scripts import dspark_device, mini_batch_sites as sites, mini_load as load, mini_load_device as device
from scripts import mini_load_report as report, mini_study_package as package
from scripts.dspark_pair import require
from scripts.mini_study import INPUTS, RESERVE
from scripts.mini_study_driver import replay_counts

ARCHIVE = "mini-batch.zip"
EXTRA = ["mini_batch_sites.py", "mini_batch_study.py", "mini_load.py", "mini_load_device.py",
         "mini_load_report.py", "mini_load_sites.py", "mini_load_dry.py", "prefetch_variants.py"]


def plan(builds):
    hashes = sites.prepare(builds)
    servers = {a: sites.settings(Path("packed"), hashes, a) for a in sites.POLICIES}
    return dict(servers=servers, runtime=runtime(), draft=dspark.draft_lock(), inputs=INPUTS,
                execution_authorized=False, reserve_s=RESERVE, limit_s=device.LIMIT,
                orders=[list(servers), list(reversed(servers))])


def freeze(work, out):
    data = plan(work/"packed")
    hashes = {k: v["site_sha256"] for k, v in data["servers"].items()}
    data["evidence"] = {}
    for name in ("graphs", "compile", "replay"):
        path = work/"graphs.json" if name == "graphs" else work/"kernels"/name/"summary.json"
        record = read(path)
        require(record["device_execution"] is False and record["builds"] == hashes, "Stale offline run")
        if name == "graphs":
            require(record["vllm_python_sha256"] == runtime()["vllm_python_sha256"] and
                    all(record["graphs"][arm]["draft"] == list(sites.DRAFT_ROWS)
                        and record["graphs"][arm]["target"] == sorted(sites.widths(arm)) for arm in hashes),
                    "Missing graph dimensions")
        else:
            require(record["source"] == sha(ROOT/"scripts/mini_load_kernels.py")
                    and record["compiler"] == "3.9.0", "Wrong compiler or source")
            if name == "compile":
                objects = record["objects"]
                require(set(objects) == {f"batch_packed_mm_True_{r}_{a}" for r in (1, 8) for a in (8, 16)}
                        and all(not obj["stats"]["scratch"] and obj["stats"]["mfma"]
                                and obj["sha256"] == sha(path.parent/(key+".hsaco"))
                                for key, obj in objects.items()), "Invalid offline objects")
            else:
                require({(r["rows"], r["projection"]) for r in record["replay"]
                         if r["arm"] == "batch" and r["kernel"] == "_packed_mm"
                         and r["exact_words"] == r["rows"]*8*32} ==
                        {(n, p) for n in sites.widths("batch") for p in ("w13", "w2")}, "Missing kernel replay")
        data["evidence"][name] = sha(path)
    replay = read(work/"scheduled.json")
    require(replay["device_execution"] is False and replay["offsets"] == 874
            and replay["width_sha256"] == sha(work/"depth.json")
            and read(work/"depth.json")["site"] == hashes["batch"]
            and replay["schedule"] == data["servers"]["batch"]["batch_policy"], "Wrong draft replay")
    data["evidence"]["scheduled"] = sha(work/"scheduled.json")
    files = package.payload(work/"packed", None, data, extra_scripts=EXTRA, extra_sites=("trim4", "batch"))
    guide = ("MINI-LOAD.md", (ROOT/"MINI-LOAD.md").read_bytes())
    return package.write_archive(out, data, chain(files, [guide]), filename=ARCHIVE)


def verify(manifest):
    require(Path.cwd().resolve() == ROOT, "Run from the extracted root")
    package.verify_files(ROOT, manifest)
    data = read(ROOT/"plan.json")
    require(canonical(data) == canonical(dict(plan(ROOT/"packed"), evidence=data["evidence"])),
            "Different batch study")
    return data


def cancel_probe():
    """Close one live loopback response and wait for the queue to clear."""
    body = dspark_device.request([129]*32, 512)
    body.update(ignore_eos=True, stream=True)
    req = urllib.request.Request(serve.ADDRESS+"/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as stream:
        for line in stream:
            if line.startswith(b"data:"):
                require(line[5:].strip() != b"[DONE]", "Stream ended before disconnect")
                choices = json.loads(line[5:]).get("choices", [])
                if choices and choices[0].get("token_ids") and not choices[0].get("finish_reason"):
                    break
        else:
            raise ValueError("Missing live stream")
    for _ in range(100):
        with urllib.request.urlopen(serve.ADDRESS+"/metrics", timeout=10) as stream:
            lines = stream.read().decode().splitlines()
        if all([float(line.split()[-1]) for line in lines
                if line.startswith("vllm:num_requests_"+state+"{")] == [0] for state in ("running", "waiting")):
            return
        time.sleep(.1)
    raise ValueError("Queue did not drain after disconnect")


class BatchDevice(device.LoadDevice):
    dispatch_table = staticmethod(sites.table)

    def admit(self):
        cfg = self.settings
        self.batch_policy = cfg.get("batch_policy")
        info = serve.call("/server_info?config_format=json")["vllm_config"]
        spec = info["speculative_config"]
        require(info["scheduler_config"]["async_scheduling"] is True
                and spec.get("num_speculative_tokens_per_batch_size") == self.batch_policy
                and spec["num_speculative_tokens"] == 7 and not spec.get("enable_adaptive_verification")
                and info["compilation_config"]["max_cudagraph_capture_size"] >= 32,
                "Unresolved draft budget or graph cap")
        self.phase("warmup-2")
        cancel_probe()
        super().admit()

    def send(self, item, i, spec, phase, sampled):
        # Start the longer two first. The other two join only after a real
        # two-request decode. The load driver verifies the shrinking tail.
        if spec["kind"] == "drain" and i < 2:
            cutoff = time.monotonic()+30
            while time.monotonic() < cutoff:
                try:
                    calls = rows(self.directory/"draft-calls.jsonl")
                    if any(c["phase"] == phase and c["num_reqs"] == 2 and not c["has_prefill"]
                           for c in calls):
                        break
                except json.JSONDecodeError:
                    pass  # writer is appending the last line
                time.sleep(.01)
            else:
                raise ValueError("Missing two-client decode before growth")
        return super().send(item, i, spec, phase, sampled)


def supervised(inputs, out, *, manifest, arm, order, end):
    """One isolated launch in the pinned offline container under an external deadline."""
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0" and not out.exists()
            and arm in sites.POLICIES and order in (0, 1), "Wrong host, launch or output")
    cutoff = device.deadline(end, time.time())
    return device._run_launch(BatchDevice, verify(manifest), inputs, out, cutoff, manifest,
                              arm, order, False, False, False)


def compare(manifest, baseline, trimmed, scheduled):
    data = verify(manifest)
    launches = []
    for arm, folder in zip(sites.POLICIES, (baseline, trimmed, scheduled), strict=True):
        trial = report.audited(folder, data, manifest)
        require(trial[0]["arm"] == arm, "Wrong comparison order")
        report.curve(trial)
        launches.append(trial)
    return [report.compare(control, launches[-1]) for control in launches[:2]]


def dry(manifest, inputs, out):
    from scripts.mini_load_dry import fixture
    data = verify(manifest)
    prompts = read(inputs)
    require(digest(prompts) == INPUTS, "Different inputs")
    out.mkdir(parents=True)
    checks, launches = [], {}
    for arm, cfg in data["servers"].items():
        policy = cfg.get("batch_policy")
        summary = dict(arm=arm, order=0, manifest=manifest, synthetic=True, sampled=False,
                       grouped=False, measurements=[])
        pairs = []
        for job in load.matrix(arm, 0):
            items = load.workloads(prompts, job["kind"], job["clients"])
            args = fixture(out/str(len(checks)), items, job, 7, batch_policy=policy)
            result = device.reduce_phase(*args, batch_policy=policy)
            counts = result["metrics"]["graphs"]
            replay_counts("\n".join(f"| {w} | {w} | 0 | FULL | {n} |" for w, n in counts.items()),
                          [result["proof"]])
            checks.append(dict(arm=arm, job=job, targets=counts))
            summary["measurements"].append(dict(spec=job, metrics=result["metrics"]))
            pairs.append(result["proof"]["requests"])
        launches[arm] = summary, pairs
        report.curve(launches[arm])
    for control in ("bf16", "trim4"):
        report.compare(launches[control], launches["batch"])
    save(out/"rehearsal.json", dict(synthetic=True, device_execution=False, checks=checks))
    print(len(checks), "synthetic phases passed")


def rehearse(release, inputs, out, checksum):
    checkout, manifest = package.extract_archive(release, out, checksum, filename=ARCHIVE)
    subprocess.run([sys.executable, "-B", "-m", "scripts.mini_batch_study", "dry", manifest,
                    str(inputs.resolve()), str((out/"evidence").resolve())], cwd=checkout, check=True,
                   env=dict(os.environ, PYTHONPATH=str(checkout.resolve()), PYTHONNOUSERSITE="1",
                            HF_HUB_OFFLINE="1"))
    package.verify_files(checkout, manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode, keys in (("freeze", ("work", "out")), ("rehearse", ("release", "inputs", "out")),
                       ("dry", ("manifest", "inputs", "out")),
                       ("compare", ("manifest", "baseline", "trimmed", "scheduled"))):
        parser = modes.add_parser(mode)
        for key in keys:
            parser.add_argument(key, type=str if key == "manifest" else Path)
        if mode == "rehearse":
            parser.add_argument("--sha256", dest="checksum", required=True)
    args = vars(cli.parse_args())
    action = {"freeze": freeze, "rehearse": rehearse, "dry": dry, "compare": compare}[args.pop("mode")]
    if result := action(**args):
        print(canonical(result))
