"""Synthetic benchmark evidence for the Mini fusion gate. No launch path."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from cdna2 import fusion, serve
from cdna2.io import digest, read, rows, save, save_rows
from cdna2.models import MINI, ROOT, models
from cdna2.runtime import runtime
from fusion_bench import (ARMS, KERNELS, TOKENS, comparison, junit, match_probes, model_cases, require,
                          validate_probe, validate_trace)


def synthesize(folder, arm, identity):
    save(folder / "SYNTHETIC", {"synthetic": True, "device_execution": False})
    device = "Synthetic MI210"
    worker = dict(synthetic=True, rank=0, rocr="0", method="none", vllm=runtime()["vllm"],
                  device_name=device, model="cdna2.mini", experts="cdna2_inkling.moe",
                  formats=["nvfp4"]*20 + ["mxfp8"]*4, loop_passes=3, visits=[1]*6 + [3]*12 + [1]*6,
                  kv="bfloat16", activation="nvfp4/mxfp8", site_sha256=identity, mini_fusion=arm if arm != "control" else None,
                  fusion_enabled=arm != "control")
    cases = [dict(format=f, tokens=t, eager=True, replay=True, isolation=True,
                  exact=sorted(["pairs", "activation", "operand", "down", "sum"] +
                               (["maximum"] if f == "nvfp4" else [])))
             for f in ("nvfp4", "mxfp8") for t in TOKENS]
    for case in cases:
        case["seed"] = 7128
        for mode in ("eager_sha256", "replay_sha256"):
            case[mode] = {key: digest([case["format"], case["tokens"], mode, key])
                          for key in case["exact"] + ["x", "ids", "gamma"]}
    save(folder / "probe.json", dict(synthetic=True, cases=cases, arm=arm, build_sha256=identity,
                                     vllm=runtime()["vllm"], device=device))
    profile = dict(synthetic=True, input_tokens=1024, output_tokens=128, repeats=5, phases={})
    for phase, n, tokens, count in (("decode", 127, 1, 1), ("prefill", 2, 512, 0)):
        kernels = {"_grouped_mm": 96, "_quantize_rows": 48 if arm == "A" else 96}
        if arm in KERNELS:
            kernels[KERNELS[arm]] = 48
        profile["phases"][phase] = dict(scheduled_tokens=n*tokens, graph_launches=n*count,
            scheduled_replays=n*count, scheduled_steps=[dict(tokens=tokens, launches=count)]*n,
            kernels=[dict(name=k+".kd", calls=v*n) for k, v in kernels.items()])
    save(folder / "profile.json", profile)
    cases = sorted(model_cases())
    xml = ET.Element("testsuite", tests=str(len(cases)), errors="0", failures="0", skipped="0", name="synthetic")
    for cls, test in cases:
        ET.SubElement(xml, "testcase", classname=cls, name=test)
    ET.ElementTree(xml).write(folder / "model.xml")
    save(folder / "model.collection.json",
         [f"tests/tiers/model/test_serving.py::{c.rsplit('.', 1)[1]}::{test}" for c, test in cases])
    out = folder / "timing"
    save(out / "config.json", dict(synthetic=True, build_sha256=identity, mode="decode-graph",
         model=MINI, revision=models()[MINI]["revision"], image=runtime()["stock_image"], prefix_cache=False,
         tp=1, full_matrix=True, mini_expert_warps=2, mini_projection="lut-32x128+lut-32x64",
         mini_linear=read(ROOT / "scripts/mini-mi210-linear.json"), mini_decode_waves=3))
    save(out / "result.json", dict(synthetic=True, fresh_starts=2, failed_application_cases=[]))
    for i in range(2):
        origin = 100*((0, 3) if arm == "control" else (1, 2))[i]
        save_rows(folder / f"hbm-{i}.jsonl", [
            dict(synthetic=True, t=origin+j, clock=origin+j, hbm_devices=[
                dict(bus="fake", used_bytes=50_000_000_000 + j, total_bytes=64*1024**3)])
            for j in range(66)])
        path = out / f"engine-{i}"
        save(path / "worker-0.json", worker)
        save(path / "server-command.json", serve.serve_command(dict(runtime="plugin", mode="decode-graph")))
        save(path / "dispatch.json", dict(synthetic=True, start_id=f"{arm}-{i}", engine=i,
             mode_requested="decode-graph", method="none", workers=[worker], device_name=device,
             build_sha256=identity, prefix_cache=False, full_graph_counts={"1":1016}, graph_replay_verified=True))
        for name, blocks in (("warmups", range(-3, 0)), ("requests", range(5))):
            records = []
            for b in blocks:
                ttft = .64 + .001*b
                rate = 32.0 + i + (0 if arm == "control" else 2.5 + .05*b)
                start = origin + (b+3)*8 + 1
                last = start + ttft + 127/rate
                records.append(dict(synthetic=True, engine=i, block=b, prompt_id=f"1024-{b}-0",
                    input_tokens=1024, output_tokens=128, concurrency=1, prompt_token_ids=[i+1]*1024,
                    output_token_ids=[i+5]*128, status="pass", done=True, finish_reason="length",
                    first_event_tokens=1, token_events=128, error=None, start=start, first=start+ttft, last=last,
                    end=last+.001, ttft_s=ttft, tpot_s=1/rate))
            save_rows(path / f"{name}.jsonl", records)


def rehearse(folder, arm, identities):
    folder.mkdir(parents=True)
    control, candidate = folder / "control", folder / arm
    for name, identity in zip(("control", arm), identities, strict=True):
        synthesize(folder / name, name, identity)

    def assess():
        probes = []
        for name, identity in zip(("control", arm), identities, strict=True):
            root = folder / name
            probes.append(validate_probe(read(root / "probe.json"), name, identity))
            junit(root / "model.xml")
            validate_trace(read(root / "profile.json"), name)
        match_probes(*probes)
        return comparison([control / "timing", candidate / "timing"], arm, identities, "fake")

    result = assess()
    rejected = {}
    engine = "timing/engine-0/"
    def slow(rows):
        # Move first/last together. Keep the measured decode interval.
        for r in rows:
            for k in ("ttft_s", "first", "last", "end"):
                r[k] += 0.4

    def unstable(rows):
        # Four slower pairs still leave a positive median gain. CI must fail.
        for r in rows[:4]:
            r["tpot_s"] = .05
            r["last"] = r["first"] + 127 * .05
            r["end"] = r["last"] + .001

    def marginal(rows):
        for r in rows:
            r["tpot_s"] = 1/32.5
            r["last"] = r["first"] + 127 * r["tpot_s"]
            r["end"] = r["last"] + .001

    for label, file, mutate in (
        ("wrong activation", engine+"dispatch.json", lambda d: d["workers"][0].update(activation="fp16")),
        ("missing W13 digest", "probe.json", lambda d: d["cases"][0]["eager_sha256"].pop("pairs")),
        ("changed W13", "probe.json", lambda d: d["cases"][1]["eager_sha256"].update(pairs="1"*64)),
        ("changed operand", "probe.json", lambda d: d["cases"][-1]["replay_sha256"].update(operand="2"*64)),
        ("changed maximum", "probe.json", lambda d: d["cases"][4]["replay_sha256"].update(maximum="3"*64)),
        ("stale graph", "probe.json", lambda d: d["cases"][0].update(replay_sha256=d["cases"][0]["eager_sha256"])),
        ("changed seed", "probe.json", lambda d: d["cases"][0].update(seed=1)),
        ("timed profile", engine+"server-command.json", lambda d: d.extend(["--profiler-config", "{}"])),
        ("missing prefill", "profile.json", lambda d: d["phases"]["prefill"]["scheduled_steps"].pop()),
        ("replay deficit", engine+"dispatch.json", lambda d: d.update(full_graph_counts={"1":634})),
        ("insufficient gain", engine+"requests.jsonl", marginal),
        ("HBM gap", "hbm-1.jsonl", lambda d: d.__delitem__(slice(12, 17))),
        ("HBM cut short", "hbm-1.jsonl", lambda d: d.__delitem__(slice(45, None))),
        ("wrong device", "hbm-1.jsonl", lambda d: d[0]["hbm_devices"][0].update(bus="other")),
        ("overlapping requests", engine+"requests.jsonl", lambda d: d[2].update(start=d[1]["start"])),
        ("missing worker", engine+"dispatch.json", lambda d: d.pop("workers")),
        ("wrong build", "timing/config.json", lambda d: d.update(build_sha256="0"*64)),
        ("fallback", "profile.json", lambda d: d["phases"]["decode"]["kernels"].pop()),
        ("graph missing", engine+"dispatch.json", lambda d: d.update(graph_replay_verified=False)),
        ("missing probe", "probe.json", lambda d: d["cases"].pop()),
        ("failed isolation", "probe.json", lambda d: d["cases"][0].update(isolation=False)),
        ("skipped model", "model.collection.json", lambda d: d.pop()),
        ("changed output", engine+"requests.jsonl", lambda d: d[2].update(output_token_ids=[9]*128)),
        ("changed warmup", engine+"warmups.jsonl", lambda d: d[0].update(output_token_ids=[9]*128)),
        ("missing request", engine+"requests.jsonl", lambda d: d.pop()),
        ("incomplete time", engine+"requests.jsonl", lambda d: d[0].update(tpot_s=None)),
        ("lower confidence bound", engine+"requests.jsonl", unstable),
        ("first-token regression", engine+"requests.jsonl", slow),
        ("missing memory", "hbm-1.jsonl", lambda d: d.clear()),
        ("overlapping starts", "hbm-0.jsonl", lambda d: [r.update(t=j) for j,r in enumerate(d)]),
        ("memory regression", "hbm-1.jsonl", lambda d: d[1]["hbm_devices"][0].update(used_bytes=60_000_000_000)),
        ("reused start", "timing/engine-1/dispatch.json", lambda d: d.update(start_id=f"{arm}-0")),
    ):
        path = candidate / file
        original = path.read_bytes()
        data = rows(path) if file.endswith(".jsonl") else read(path)
        mutate(data)
        (save_rows if file.endswith(".jsonl") else save)(path, data)
        try:
            assess()
        except (KeyError, ValueError, TypeError) as exc:
            rejected[label] = str(exc)
        else:
            raise AssertionError(label)
        finally:
            path.write_bytes(original)
    require(assess() == result, "rehearsal did not roll back")
    report = dict(synthetic=True, device_execution=False, qualified=False, variant=arm, identities=identities,
                  simulated_result=result, rejected=rejected, independent_accuracy="not evaluated")
    save(folder / "dry-run.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("builds", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    for arm in ARMS:
        ids = [fusion.verify(args.builds / a / "site", a, args.builds / "control/site")
               for a in ("control", arm)]
        report = rehearse(args.output / arm, arm, ids)
        print(arm, "synthetic only", len(report["rejected"]), "rejections, never qualified")
