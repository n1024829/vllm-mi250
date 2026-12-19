"""Freeze a private-input-free reader package or exercise its synthetic driver."""
import argparse
from itertools import chain
from pathlib import Path
from unittest.mock import patch

from cdna2 import dspark_observe as obs
from cdna2.io import append, digest, read, rows, save, sha
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts import mini_load_sites, mini_reader, mini_study_package as package
from scripts.dspark_pair import require
from scripts.mi210 import reader_report, reader_study
from scripts.mi210.reader_sites import ARMS
from scripts.mini_study import INPUTS
from scripts.mini_study_dry import Synthetic

NAME = "mini-readers.zip"
EXTRA = ["mini_load.py", "mini_load_sites.py", "mini_reader.py", "prefetch_variants.py",
         "mi210/chunk_sites.py", "mi210/chunk_report.py", "mi210/reader_study.py",
         "mi210/reader_report.py", "mi210/reader_sites.py", "mi210/reader_package.py"]


def offline(plan, work, prior):
    objects = {}
    for mode in ("compile", "replay"):
        path = work/"final"/mode/"summary.json"
        data = read(path)
        require(data["device_execution"] is False and data["compiler"] == "3.9.0"
                and data["source"] == sha(ROOT/"scripts/reader_offline.py") and data["sites"] == plan["sites"],
                "Changed reader evidence")
        if mode == "compile":
            objects = data["objects"]
            require(set(objects) == {f"{a}_{i}" for a in ARMS for i in (0, 1)} |
                    {f"{a}_{i}_c4" for a in (*mini_reader.KQ, "q8local") for i in (0, 1)} |
                    {"combine_0", "combine_1", "wide_mm_1", "wide_mm_8"}, "Missing reader objects")
            for k, obj in objects.items():
                stats = obj["stats"]
                arm = k.split("_")[0]
                if k.startswith("mfma16_"):
                    mini_reader.check_reader(stats)
                if arm in mini_reader.KQ or arm == "q8local":
                    matrix = mini_reader.KQ.get(arm, 16)
                    strides = mini_reader.kq_strides(32, 12 if k.endswith("_c4") else 24)
                    require(obj["warps"] == 4 and obj["options"] == dict(matrix_instr_nonkdim=matrix)
                            and obj["constants"]["BLOCK_Q"] == 8 and obj["aligned"] == (k.split("_")[1] == "1")
                            and all(obj["constants"][s] == v for s, v in strides.items()), "Wrong reader layout")
                    mini_reader.check_reader(stats, 8, matrix, original_qk8=arm == "q8local")
                require(sha(path.parent/(k+".hsaco")) == obj["sha256"] and stats["wavefront_size"] == 64
                        and not stats["private_segment_fixed_size"] and not stats["vgpr_spill_count"]
                        and (stats["mfma"] or k.startswith("combine")), "Invalid gfx90a object")
        else:
            require([(r["clients"], r["shared"], r["lengths"]) for r in data["replay"]] == [
                (1, False, [8]), (4, True, [8]*4), (4, False, [8, 1, 7, 0]), (4, False, [8]*4)],
                "Incomplete CPU replay")
        plan[mode] = sha(path)
    builds = mini_load_sites.prepare(prior/"sites")
    require(plan["parent"] == builds["bf16"], "Unmatched packed parent")
    for mode in ("compile", "replay"):
        path = prior/"offline"/mode/"summary.json"
        data = read(path)
        require(data["builds"] == builds and data["source"] == sha(ROOT/"scripts/mini_load_kernels.py")
                and data["compiler"] == "3.9.0" and data["device_execution"] is False, "Wrong load evidence")
        if mode == "compile":
            for repeat in (1, 8):
                name = f"wide_packed_mm_True_{repeat}_16"
                obj = data["objects"][name]
                require(obj["sha256"] == sha(path.parent/(name+".hsaco")) and obj["stats"]["text_sha256"]
                        == objects[f"wide_mm_{repeat}"]["stats"]["text_sha256"], "Wide machine code drift")
        else:
            require(sorted((r["rows"], r["projection"], r["exact_words"]) for r in data["replay"]
                           if r["arm"] == "wide") == [(n, p, 8*n*64) for n in (24, 32) for p in ("w13", "w2")],
                    "Missing wide replay")
        plan["wide_"+mode] = sha(path)


def freeze(work, prior, out):
    sites = work/"readers"
    plan = read(sites/"plan.json")
    plan["base"] = package.make_plan(prior/"sites")
    offline(plan, work, prior)
    def members():
        for arm in ARMS:
            folder = sites/arm
            require(verified_site(folder/"site") == plan["sites"][arm], "Different wheel")
            for path in [folder/"build.json", folder/read(folder/"build.json")["wheel"], *(folder/"site").rglob("*")]:
                if path.is_file() and "__pycache__" not in path.parts:
                    require(not path.is_symlink(), "Unexpected link")
                    yield "readers/"+path.relative_to(sites).as_posix(), path.read_bytes()
    base = package.payload(prior/"sites", None, plan, extra_scripts=EXTRA)
    return package.write_archive(out, plan, chain(base, members()), filename=NAME)


def verify(manifest):
    package.verify_files(ROOT, manifest)
    plan = read(ROOT/"plan.json")
    require(Path.cwd().resolve() == ROOT and plan["execution_authorized"] is False
            and digest(plan["base"]) == digest(package.make_plan(ROOT/"packed"))
            and plan["parent"] == verified_site(ROOT/"packed/bf16/site")
            and set(plan["sites"]) == set(ARMS) and all(verified_site(ROOT/"readers"/a/"site") == v
                for a, v in plan["sites"].items()), "Different reader package")
    return plan


def trace_fixture(arm, n):
    wide = n == 4 and arm == "wide"
    names = (["_reader_"+arm]*(8 if n == 1 else 16)+["_rel_attention_kernel"]*43+
             ["_split_combine_kernel"]*(51 if n == 1 else 59)+
             ["_wide_mm" if wide else "_packed_mm"]*88+["_grouped_mm"]*8)
    return [dict(name=name, ph="X", cat="kernel", ts=i, dur=1.25) for i, name in enumerate(names)]+[
        dict(name="hipGraphLaunch", ph="X", cat="hip_runtime", ts=i, dur=1) for i in range(2)]


class Fixture(Synthetic):
    """Simulate slot reuse and clocks. No scheduling or latency prediction."""
    def fake_queue(self, items, seed, grouped):
        result = []
        for start in range(0, len(items), 4):
            part = self.batch(items[start:start+4], seed, hits=262144, probe=False)
            for i, r in enumerate(part):
                base = 1.+(start//4)*3.+(0 if grouped else .1*i)
                r.update(start=base, first=base+.1, last=base+2.9, end=base+3.,
                         timeline=[[base+.1, 1], [base+2.9, 255]])
            result.extend(part)
        return result

    def mock_receipts(self, arm, batches):
        directory = self.directory
        events = list(rows(directory/obs.SCHEDULE))
        clocks = {(b["phase"], r["prompt"]): r for b in batches
                  for r in read(directory/(b["phase"]+"-clock.json"))}
        for event in events:
            if event["returned"]:
                continue
            for s in event["slots"]:
                if not s["admitted"] or s["prompt_tokens"] < 262144:
                    continue
                phase, owner = event["phase"], s["owner_sha256"]
                append(directory/"cache-lookups.jsonl", dict(phase=phase, prompt=s["prompt_tokens"],
                       owner_sha256=owner, same_key=True, bound=s["prompt_tokens"]-1,
                       hit=s["computed"], draft_groups=1))
                if s["prompt_tokens"] == 262176:
                    t = clocks[phase, s["prompt_sha256"]]["start"]
                    append(directory/"queue.jsonl", dict(owner=owner, queued=t+.02))
                    append(directory/"admit.jsonl", dict(owner=owner, admitted=t+.04))
        for phase, n in (("measured-20", 1), ("measured-21", 4)):
            seq = [e["seq"] for e in events if not e["returned"] and e["phase"] == phase][5]
            save(directory/(phase+"-trace-step.json"), dict(seq=seq, phase=phase))
            save(directory/(phase+"-trace.json"), dict(traceEvents=trace_fixture(arm, n)))


def rehearse(manifest, inputs, out, arm, order):
    plan = verify(manifest)
    require(digest(inputs) == INPUTS, "Changed input")
    with (patch("socket.socket", side_effect=AssertionError("No network")),
          patch("subprocess.Popen", side_effect=AssertionError("No launch"))):
        driver = Fixture(inputs, plan["base"]["servers"])
        result = reader_study.run(driver, ROOT/"readers", plan, arm, order, out, 60000, clock=lambda: 0)
        checked = reader_report.audited(out, plan, inputs)
        require(not driver.active and result["synthetic"] and digest(checked) == digest(result), "Invalid rehearsal")
    package.verify_files(ROOT, manifest)
    save(out/"dry.json", dict(synthetic=True, device_execution=False, manifest=manifest, arm=arm, order=order,
                             clocks=len(result["clocks"]), profiles=sorted(result["profiles"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "dry", "review"))
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--manifest")
    parser.add_argument("--arm", choices=ARMS, default="control")
    parser.add_argument("--order", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "freeze":
        print(freeze(args.source, args.prior, args.out))
    elif args.mode == "review":
        require(args.runs and not args.out.exists(), "Need results and fresh destination")
        plan, inputs = verify(args.manifest), read(args.source)
        save(args.out, reader_report.review([reader_report.audited(p, plan, inputs) for p in args.runs]))
    else:
        rehearse(args.manifest, read(args.source), args.out, args.arm, args.order)
