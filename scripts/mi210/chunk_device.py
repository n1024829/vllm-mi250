"""Adapters for use inside a separately admitted supervisor. No automatic execution."""
from pathlib import Path
import time

from cdna2.io import digest, read, save, sha
from scripts import mini_dspark_bench as bench, mini_load as load, mini_load_device as device
from scripts.dspark_pair import require
from scripts.mi210 import chunk_report as report
from scripts.mi210.chunk_sites import ARMS
from scripts.mini_study import BASE
from scripts.mini_study_driver import replay_counts


def prompt(inputs, index, length):
    start = index*4096
    ids = inputs["history"][start:start+length]
    require(len(ids) == length and length in report.LENGTHS and index in range(3), "Invalid prefix")
    return dict(input_ids=ids, max_tokens=32)


def settings(directory, plan, arm, profile):
    cfg = bench.settings_for(directory, plan["sites"], arm, "greedy", 4096)
    cfg.update(target="bf16", arm=arm, length=8704, sampling=dict(cfg["sampling"], temperature=0.))
    cfg["env"]["CDNA2_CHUNK_MODE"] = "profile" if profile else "timing"
    cfg["argv"][cfg["argv"].index("--max-model-len")+1] = "8704"
    return cfg


def cohort(driver, items, seed, kind, sampled):
    n = len(items)
    phase = f"measured-{driver.index}"
    driver.index += 1
    driver.phase(phase)
    before = driver.snapshot(phase+"-before")
    streams = load.pump(items, n, lambda item, _: load.fetch(item, seed, kind != "application", sampled))
    device.wait(driver.directory, phase, n)
    after = driver.snapshot(phase+"-after")
    save(driver.directory/(phase+".private.json"), streams)
    spec = dict(kind=kind, clients=n, length=len(items[0]["input_ids"]), seed=seed)
    return device.reduce_phase(driver.directory, phase, items, streams, before, after, spec, 7)


class Probe(device.Device):
    def check_dispatch(self, out, cfg, *, final=False):
        keys = [f"prefill/{n}/{fmt}" for n in ARMS[cfg["arm"]] for fmt in ("mx", "nv")]
        seen = read(out/"verifier-dispatch.json")["keys"]
        bench.check(out, cfg, self.formats, prefill_keys=keys if final else [k for k in keys if k in seen])

    def measure_short(self, arm, order, profile, plan_hash):
        mark = self.offset()
        warm = [cohort(self, [prompt(self.inputs, 0, n)], 181220, "prefill", False)
                for n in report.LENGTHS if n != 3840]
        replay_counts(self.graph_log(mark), [r["proof"] for r in warm])
        require(self.index == 8, "Wrong profile boundary")
        mark = self.offset()
        proofs, samples = [], []
        for i, length in report.matrix(order, profile):
            item = prompt(self.inputs, i, length)
            result = cohort(self, [item], 181221, "prefill", False)
            proof, metrics = result["proof"], result["metrics"]
            proofs.append(proof)
            request, = proof["requests"]
            require(request["prompt"] == digest(item["input_ids"]), "Changed prompt")
            blocks = report.chunks(self.directory, proof["phase"], arm, length, "profile" if profile else "timing")
            row = dict(spec=[i, length], chunks=blocks,
                       proof={k: request[k] for k in ("prompt", "output", "finish", "tokens")})
            if not profile:
                row.update(ttft=request["ttft"], decode=request["decode_tps"], server=metrics["server_prefill_s"])
            samples.append(row)
        graphs = replay_counts(self.graph_log(mark), proofs)
        self.check_dispatch(self.directory, self.settings, final=True)
        return dict(arm=arm, order=order, profile=profile, plan=plan_hash, samples=samples,
                    peak_hbm_bytes=self.peak(), graphs=graphs, site=self.settings["site_sha256"])


class LongProbe(device.Device):
    """Pass to mini_headroom.run with chunk_probe=True, after normal preflight."""
    def open(self):
        require(self.settings.get("chunk_probe") and self.settings["site_sha256"] == self.expected_site,
                "Unexpected long build")
        super().open()

    def run(self, stage, seeds, path):
        require(stage == "long" and self.settings.get("chunk_probe") and
                self.settings["site_sha256"] == self.expected_site, "Unexpected long build")
        result = super().run(stage, seeds, path)
        result["windows"] = report.chunks(self.directory, "measured-3", "control", 262656, "long")
        result["reader_times"] = report.readers(self.directory, result["batches"])
        return result


def short(driver, directory, plan, arm, order, profile, out, end):
    """Supervisor supplies verified manifest, inputs, formats and a protected deadline."""
    require(isinstance(driver, Probe) and arm in ARMS and order in (0, 1)
            and type(profile) is bool and not out.exists(), "Invalid probe")
    deadline = device.deadline(end, time.time())
    driver.plans = {"short": {BASE: settings(Path(directory), plan, arm, profile)}}
    with driver.limit(deadline):
        try:
            driver.start(BASE, False, out)
            data = driver.measure_short(arm, order, profile, digest(plan))
            save(out/"probe.private.json", data)
            save(out/"receipt.json", dict(sha256=sha(out/"probe.private.json"), profile=profile))
            return data
        except BaseException as exc:
            if out.exists():
                save(out/"failure.json", dict(phase=driver.index, error=type(exc).__name__))
            raise
        finally:
            driver.close()


def supervised(inputs, out, *, manifest, end, mode, index):
    """One externally supervised diagnostic in the pinned image. No CLI or VM operations."""
    import os
    from importlib.metadata import version
    from cdna2.models import ROOT
    from scripts.mi210 import chunk_package, sampler_repeat
    from scripts import mini_headroom
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0" and
            Path.cwd().resolve() == ROOT and not out.exists() and type(index) is int
            and mode in ("timing", "profile", "long", "sampler"), "Wrong host or job")
    device.deadline(end, time.time())
    plan = chunk_package.verify(manifest)
    device.check_version()
    import triton
    require(triton.__version__ == "3.8.0" and version("triton") == "3.8.0+git669b31ac.rocm10.1.0",
            "Unexpected ROCm compiler")
    model = Path("/model")
    require(not device.checkpoint_check(model, hash_weights=True) and
            device.dspark.verify_draft(Path("/mtp")) == plan["base"]["draft"], "Changed weights")
    cls = {"long": LongProbe, "sampler": device.Device}.get(mode, Probe)
    driver = cls(read(inputs), plan["base"]["servers"])
    driver.formats = device.expert_formats(read(model/"hf_quant_config.json"), 24)
    if mode == "long":
        require(index == 0, "One cold fill only")
        driver.expected_site = plan["long_site"]
        return mini_headroom.run(driver, out, end, chunk_probe=True)
    if mode == "sampler":
        require(0 <= index < len(sampler_repeat.JOBS), "Unexpected sampler job")
        seed, arm = sampler_repeat.JOBS[index]
        with driver.limit(device.deadline(end, time.time())):
            try:
                driver.start("bf16/"+arm, False, out)
                record = sampler_repeat.measure(driver, seed, arm)
                save(out/"receipt.json", dict(sha256=sha(out/"repeat.private.json"), manifest=manifest))
                return record
            finally:
                driver.close()
    require(0 <= index < 8, "Unexpected launch")
    order, slot = divmod(index, 4)
    return short(driver, ROOT/"chunks", plan, plan["order"][order][slot], order, mode == "profile", out, end)
