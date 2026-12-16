"""CPU-only rehearsal. No device actions, paths to live weights, or external inputs."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from cdna2 import serve
from cdna2.io import digest, save
from scripts import dspark_fake as fake, dspark_pair as pair, mini_decode as study
from scripts import mini_decode_fixed as fixed


def cases():
    base = fake.synthetic()
    result = {}
    for i in range(12):
        name = f"work{i:02d}"
        item = deepcopy(base["d" if i == 11 else "a"])
        item.update(input_ids=[i+1]*(3+i), held_out=i in (10, 11), simulate_cap=i in (2, 4, 6, 8))
        result[name] = item
    return result


class Driver(fake.Fake):
    @contextmanager
    def engine(self, cfg, out, index):
        with super().engine(cfg, out, index) as d:
            worker, = d["workers"]
            worker.update(synthetic=True, site_sha256=cfg["build_sha256"], fusion_enabled=self.arm != "control")
            if self.arm != "control":
                worker["dspark_fusion"] = self.arm
            save(out / "worker-0.json", worker)
            yield dict(d, synthetic=True)


def simulate(root, kind, arm, index, repeats, fault=None):
    root.mkdir()
    site = digest(["synthetic", arm])
    plan = dict(fake.plan(root, fixed.MODE, cases(), 1 if kind == "c1" else 2, repeats),
                graph_only=True, build=site)
    driver = Driver(fault)
    driver.arm = arm
    start = digest([str(root), arm, index])[:32]
    pair.measure_start(root, plan, driver, pair.cohorts(plan), "dspark", index, start)
    return study.native_record(root, plan, arm, index, kind, record_graph=True)


def example(candidate="A", repeats=3, *, root=None):
    sites = {k: digest(["synthetic", k]) for k in study.PAIRS[candidate]}
    records = []
    # One simulated DSpark start per kind/arm/order in CLI rehearsal.
    # Unit tests can also use small deterministic receipts with no I/O.
    for kind, arm, i in study.schedule(candidate):
        row = dict(kind=kind, arm=arm, index=i, site=sites[arm], synthetic=True)
        if kind == "probe":
            records.append(dict(row, cases=14, probe_sha256=digest("matched bits")))
            continue
        row.update(start_sha256=digest([kind, arm, i]), worker_sha256=digest(arm), bus="fake",
                   proof_sha256=digest(["proof", kind]), recovery_sha256=digest("recovery"),
                   stream_sha256=digest(["fixed", i]), warmup_count=3)
        counter = dict(steps=200, accepted=440, proposed=1400, verified=1400,
                       **{f"pos{j}": v for j, v in enumerate([150, 100, 70, 60, 30, 20, 10])})
        metrics = dict(ttft_s=.25, total_s=2., throughput_tps=64., decode_tps=74., peak_hbm_bytes=10000)
        if kind in ("profile", "fixed"):
            row.update(prompt_sha256=fixed.PROMPTS[i], combined=arm != "control", fusion_enabled=arm != "control",
                       full_counts={"8": 205}, counters=counter, retired_slots=5, live_draft_replays=200,
                       batches=[dict(metrics=metrics, cases=[str(i)], lengths=[128], finish=["forced"])]*5)
        elif root is not None:
            row = simulate(root / f"{kind}-{arm}-{i}", kind, arm, i, repeats)
        else:
            width = 1 if kind == "c1" else 2
            names = sorted(cases())
            groups = [names[j:j+width] for j in range(0, 12, width)]*repeats
            row.update(outputs={k: digest(k) for k in names}, full_counts={str(width*8): 10000},
                       warmup_counts=[counter]*3, stream_sha256=digest(groups),
                       batches=[dict(metrics=metrics, counts=deepcopy(counter), cases=g,
                                     lengths=[8]*width, finish=["stop"]*width) for g in groups])
        if kind in ("profile", "profile2"):
            row.update(trace_sha256=digest(["trace", kind, arm]), target_replays=40, traced_steps=40, width16=12,
                       kernel_counts=fixed.expected_counts(arm, 40))
        records.append(row)
    if root is not None:
        recovery = next(r["recovery_sha256"] for r in records if r["kind"] == "c1")
        for r in records:
            if r["kind"] in ("fixed", "profile"):
                r["recovery_sha256"] = recovery
    return records, sites


def failures(records, sites, candidate, repeats):
    faults = {
        "hash": lambda r: r[0].update(site="0"*64),
        "bits": lambda r: r[1].update(probe_sha256="f"*64),
        "dispatch": lambda r: r[3]["kernel_counts"].update(_mini_prepare=0, _mini_sum8=0),
        "fallback": lambda r: r[5].update(width16=0),
        "profile_in_timing": lambda r: r[6].update(trace_sha256="e"*64),
        "missing_pair": lambda r: r[7]["batches"].pop(),
        "replay": lambda r: r[10].update(full_counts={}),
        "acceptance": lambda r: r[7]["batches"][0]["counts"].update(steps=1, proposed=7, verified=7,
                accepted=0, **{f"pos{j}": 0 for j in range(7)}),
        "ids": lambda r: r[11].update(stream_sha256="0"*64),
        "stop": lambda r: r[8]["batches"][0].update(finish=["invalid"]),
        "warmups": lambda r: r[9].update(warmup_count=0),
        "recovery": lambda r: r[-1].update(recovery_sha256="0"*64),
        "reuse": lambda r: r[-1].update(start_sha256=r[-2]["start_sha256"]),
        "order": lambda r: r.reverse(),
        "incomplete": lambda r: r.pop(),
    }
    result = {}
    for name, mutate in faults.items():
        changed = deepcopy(records)
        mutate(changed)
        try:
            study.compare(changed, sites, candidate, repeats, synthetic=True)
        except ValueError as exc:
            result[name] = str(exc)
        else:
            raise AssertionError(f"failed open on {name}")
    try:
        study.compare(records, sites, candidate, repeats)
    except ValueError as exc:
        result["live_promotion"] = str(exc)
    else:
        raise AssertionError("rehearsal cannot be device evidence")
    return result


def rehearse(root, arm, repeats):
    with (patch("subprocess.Popen", side_effect=AssertionError("no process")),
          patch("socket.socket", side_effect=AssertionError("no network")),
          patch.object(serve, "serving", side_effect=AssertionError("no server"))):
        root.mkdir(parents=True)
        save(root / "SYNTHETIC", True)
        records, sites = example(arm, repeats, root=root)
        result = study.compare(records, sites, arm, repeats, synthetic=True)
        component = dict(arm=arm, site=sites[arm], seed=7128, synthetic=True, results=[
            dict(format=fmt, rows=n, component="prepare" if arm == "A" else "sum8", bits_equal=True,
                 pairs_ms=[dict(base=1., test=1.)]*20)
            for fmt in ("nvfp4", "mxfp8") for n in (8, 64, 128)])
        config = dict(candidate=arm, sites=sites)
        study.check_components(component, config)
        component["results"][0]["bits_equal"] = False
        try:
            study.check_components(component, config)
        except ValueError as exc:
            rejected = dict(component_bits=str(exc), **failures(records, sites, arm, repeats))
        else:
            raise AssertionError("component failure was accepted")
        result.update(rejected=rejected, component_fixture=True,
                      simulated_starts=10, fixture_receipts=["probe", "profile", "fixed", "profile2 kernel counts"])
        save(root / "records.json", records)
        save(root / "rehearsal.json", result)
        print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("output", type=Path)
    cli.add_argument("arm", choices=study.PAIRS)
    cli.add_argument("--repeats", type=int, choices=(3, 5), default=3)
    args = cli.parse_args()
    rehearse(args.output, args.arm, args.repeats)
