"""One-host MI250 diagnostic. Share a fresh results mount between isolated Docker networks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from threading import Barrier
import time

from cdna2 import bench, report, serve, telemetry, topology, traffic
from cdna2.io import append, read, rows, save
from cdna2.models import MINI, checkpoint_check, model_shape, models
from cdna2.spec_bench import memory

ROLES = ("replica0", "replica1", "tp2")


def config(root, role):
    pair = topology.pair(read(root/"inventory.json"), read(root/"ranks.json"))
    if read(root/"inventory.json").get("synthetic", True):
        raise ValueError("Require real host inventory")
    return pair["rocr"] if role == "tp2" else [pair["rocr"][ROLES.index(role)]]


def measure(root, role):
    devices = config(root, role)
    if os.environ["ROCR_VISIBLE_DEVICES"] != ",".join(map(str,devices)):
        raise ValueError("Wrong die selection")
    if checkpoint_check(Path("/model"), hash_weights=True):
        raise ValueError("Verify local Mini")
    out = root/role
    out.mkdir()
    slots = range(4) if role == "tp2" else range(ROLES.index(role),4,2)
    trial = dict(runtime="plugin", checkpoint="/model", tp=len(devices), gpu_ids=devices,
                 revision=models()[MINI]["revision"], prefix_cache=False, mode="decode-graph",
                 shape=model_shape(models()[MINI]), traffic=True, concurrent_users=[4], **bench.build_identity())
    save(out/"config.json", trial)
    with memory(out), serve.serving(trial, out) as dispatch:
        if "MI250" not in dispatch["device_name"]:
            raise ValueError("Device identity is not MI250")
        if not traffic.fits(read(out/"capacity.json"),[1152]*len(slots)):
            raise ValueError("Insufficient capacity")
        prompts = {i:traffic.prompt(1024,i) for i in slots}
        for block in range(-1,5):
            if len(devices) == 1:
                marker = f"ready-{block}"
                (out/marker).touch(exist_ok=False)
                stop = time.monotonic()+300
                while not all((root/r/marker).is_file() for r in ROLES[:2]):
                    if time.monotonic() > stop:
                        raise TimeoutError("Replica rendezvous")
                    time.sleep(.01)
            barrier = Barrier(len(slots), timeout=10)
            def stream(i):
                barrier.wait()
                return dict(serve.stream_request(prompts[i],128,str(i)), engine=0, block=block, concurrency=4)
            with ThreadPoolExecutor(len(slots)) as pool:
                for row in pool.map(stream,slots):
                    append(out/"streams.jsonl",row)
        time.sleep(11)
        counts = serve.graph_counts((out/"logs/server.log").read_text(errors="replace"))
        save(out/"replay.json",dict(counts=counts,users=len(slots)))


def compare(root):
    builds = set()
    batches = {"replicas":[], "tp2":[]}
    hbm = {}
    for role in ROLES:
        out = root/role
        ids = config(root,role)
        trial = read(out/"config.json")
        builds.add(trial["build_sha256"])
        dispatch = read(out/"dispatch.json")
        size = 4 if role == "tp2" else 2
        replay = read(out/"replay.json")
        hbm[role] = telemetry.summarize(rows(out/"hbm.jsonl"))
        if (trial["gpu_ids"] != ids or trial["tp"] != len(ids) or trial["prefix_cache"]
                or trial["revision"] != models()[MINI]["revision"] or trial["mode"] != "decode-graph"
                or "MI250" not in dispatch["device_name"] or len(hbm[role]) < len(ids)
                or replay["users"] != size or replay["counts"].get(str(size),0) < 2):
            raise ValueError("Missing per-die, matching or replay evidence")
        data = rows(out/"streams.jsonl")
        if (len(data) != size*6 or any(r["input_tokens"] != 1024 or r["concurrency"] != 4 for r in data)
                or any(sum(r["block"] == b for r in data) != size for b in range(-1,5))):
            raise ValueError("Incomplete request set")
        batches["tp2" if role == "tp2" else "replicas"].extend(data)
    if len(builds) != 1:
        raise ValueError("Different builds")
    results = {}
    parity = []
    for arm,batch in batches.items():
        for b in range(-1,5):
            cohort = [r for r in batch if r["block"]==b]
            if not report.cohort_valid(cohort,4):
                raise ValueError("Incomplete overlap or invalid streams")
        parity.append(sorted((r["block"],r["prompt_id"],r["prompt_token_ids"],r["output_token_ids"]) for r in batch))
        results[arm] = report.request_metrics([r for r in batch if r["block"] >= 0])[0]
    if parity[0] != parity[1]:
        raise ValueError("Mismatched inputs or committed tokens")
    return dict(diagnostic=True,qualified=False,metrics=results,observed_buses=hbm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=(*ROLES,"compare"))
    cli.add_argument("--root",type=Path,default=Path("/results"))
    args = cli.parse_args()
    if args.role == "compare":
        save(args.root/"comparison.json",compare(args.root))
    else:
        measure(args.root,args.role)
