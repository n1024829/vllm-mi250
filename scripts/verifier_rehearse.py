"""Exercise the verifier round offline. All worker events and timings are synthetic."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from cdna2 import linear_timing, serve, verifier, verifier_routes
from cdna2.io import digest, read, save, save_rows, sha
from cdna2.models import MINI, models
from cdna2.runtime import runtime
from scripts import dspark_fake as fake, dspark_pair as pair
from scripts import verifier_select as select, verifier_stage as stage, verifier_study as study


def series(names, winner):
    return {n: [(0.9 if n == winner else 1.0) + j * .0001 for j in range(15)] for n in names}


def component_fixtures(root):
    for tokens in (0, 8, 16):
        out = root / (f"linear-{tokens}" if tokens else "expert")
        out.mkdir(parents=True)
        config = dict(devices=[dict(name="synthetic MI210", arch="gfx90a", supported=True)],
                      build_sha256="synthetic", vllm=runtime()["vllm"] + "+fake")
        values = []
        if tokens:
            config.update(tokens=tokens, seed=20261212)
            for s, n, k, fp32 in linear_timing.shapes():
                names = [select.name(p) for p in linear_timing.launches(s, n)]
                samples = series(names[:-1], names[1] if n != 32 else None)
                values.append(dict(tokens=tokens, streams=s, n=n, k=k, dtype="torch.float32" if fp32 else "torch.bfloat16",
                                   samples_us=samples, median_us={p: median(v) for p, v in samples.items()},
                                   rejected={names[-1]: 1}, control=names[0]))
        else:
            source = out / "verifier_projections.py"
            source.write_text("# Synthetic fixture only\n", encoding="utf8")
            config.update(revision=models()[MINI]["revision"], source=sha(source), seed=verifier.SEED)
            for nv in (True, False):
                for width in (8, 16):
                    for pattern in verifier.PATTERNS:
                        arm = ("packed_w13" if width == 8 else "thin64") if nv else "thin"
                        samples = series(verifier.expert_arms(nv), arm)
                        values.append(dict(**verifier.histogram(verifier.routes(width, pattern)),
                                           pattern=pattern, format="nvfp4" if nv else "mxfp8",
                                           samples_ms=samples, median_ms={p: median(v) for p, v in samples.items()}))
        save(out / "config.json", config)
        save_rows(out / "components.jsonl", values)
        save(out / "complete.json", dict(cases=len(values), config=sha(out / "config.json"),
             data=sha(out / "components.jsonl"), **({} if tokens else {"checkpoint_verified": True})))


class FakeEngine(fake.Fake):
    def __init__(self, job):
        super().__init__()
        self.job = job

    @contextmanager
    def engine(self, cfg, out, index):
        with super().engine(cfg, out, index) as dispatch:
            job = self.job
            worker, = dispatch["workers"]
            worker.update(fusion_enabled=job["fusion"], formats=["nvfp4"] * 20 + ["mxfp8"] * 4)
            if job["fusion"]:
                worker.update(mini_fusion="A", dspark_fusion="A")
            save(out / "worker-0.json", worker)
            if job["capture"]:
                recorder = object.__new__(verifier_routes.RouteRecorder)
                recorder.path = out / verifier_routes.FILE
                recorder.buffer = SimpleNamespace(fill_=lambda v: None)
                fixtures = {n: [verifier.histogram(verifier.routes(n, verifier.PATTERNS[i % 5]))
                                for i in range(48)] for n in (8, 16)}
                recorder.collect = lambda live: fixtures[sum(live)]
                self.simulation.worker._route_recorder = recorder
            if job["table"]:
                save(out / "verifier-dispatch.json", dict(table=digest(job["table"]),
                     keys=study.expected_keys(job["table"])))
            yield dispatch


def leg(root, cases, clients, variant, index, *, capture=False, table=None, repeats=1):
    job = dict(variant=variant, index=index, capture=capture, fusion=variant.startswith("A"), table=table)
    plan = fake.plan(root, "decode-graph", cases, clients, repeats)
    plan.update(job=job, graph_only=True, cases_sha256=digest(cases), controls="synthetic")
    study.execute(root, plan, FakeEngine(job))
    return study.verify(root)


def rehearse(root, cases, builds=None, repeats=1):
    with (patch("socket.socket", side_effect=AssertionError("No network")),
          patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
          patch.object(serve, "serving", side_effect=AssertionError("No server"))):
        captures = [leg(root / f"capture-{n}", cases, n, "control", 0, capture=True, repeats=repeats)
                    for n in (1, 2)]
        component_fixtures(root)
        selection = select.select(root, "synthetic", captures, synthetic=True)
        save(root / "selection.json", selection)
        variants = stage.variants(selection["table"])
        if builds:
            for name in variants:
                stage.prepare(builds, name, selection, create=True)
        reports = []
        for n in (1, 2):
            # Rehearse all combinations in the wheel builder, then exercise
            # the native engine and proof flow on the combined candidate.
            legs = [leg(root / f"c{n}-{key}-{idx}", cases, n, key, idx, repeats=repeats,
                        table=variants[key][1] if key in variants else None)
                    for key, idx in (("control", 0), ("A-both", 0), ("A-both", 1), ("control", 1))]
            reports.append(study.compare(legs))
        result = dict(source="synthetic", device_execution=False, calls=[c["routes"]["calls"] for c in captures],
                      linear=len(selection["table"]["linear"]), expert=len(selection["table"]["expert"]),
                      paired_requests=[r["requests"] for r in reports], wheels=list(variants) if builds else [])
        save(root / "report.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--builds", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--repeats", type=int, choices=(1, 3, 5), default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cases = fake.synthetic()
    if args.inputs:
        pair.require(sha(args.inputs) == pair.INPUT_SHA, "Unexpected private inputs")
        cases = read(args.inputs)
    print(rehearse(args.output, cases, args.builds, args.repeats))
