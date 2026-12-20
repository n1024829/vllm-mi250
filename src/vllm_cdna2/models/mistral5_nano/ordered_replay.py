"""Replay the frozen Nano histories with the offline FP32 substitutions."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint
from vllm_cdna2.models.mistral5_nano import layout, model, ordered_fp32, weights
from vllm_cdna2.models.mistral5_nano.guest_cpu import verify_files
from vllm_cdna2.models.mistral5_nano.layer0_study import CONTROL
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, inventory, layer_observer, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import check_plan
from vllm_cdna2.models.mistral5_nano.parity import ExpertRows, pools, prepared


@torch.inference_mode()
def forward(values, prefix, kind, moe, streams, size):
    bank = weights.Bank("cpu", 0, 1, False)
    bank.values = values
    bank.serial_projections = True
    trace = []
    bank.observer = layer_observer(trace)
    pieces, cache, start = [], None, 0
    for chunk in (streams[:size], *streams[size:].split(1)):
        cache, meta = pools(kind, start, start + len(chunk), cache)
        pieces.append(model.block(bank, prefix, kind, moe, chunk, cache, meta, lambda x: x))
        start += len(chunk)
    return torch.cat(pieces), trace


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "Use fresh CPU output")
    torch.set_num_threads(1)
    plan = check_plan(args.plan.read_bytes(), (args.model / "config.json").read_bytes())
    require(sha(args.control / "summary.json") == CONTROL, "Changed reference")
    info = read(args.control / "summary.json")
    require(
        torch.__version__ == info["torch"] and (not args.ntfs or sha(args.ntfs) == info["ntfs"]),
        "Changed CPU environment or checkpoint receipt",
    )
    stamps = verify_files(args, plan)
    index = read(args.model / "consolidated.safetensors.index.json")["weight_map"]
    core, experts = target.text_plan(index)
    args.out.mkdir(parents=True)
    report = dict(
        cpu_only=True,
        teacher_forced=True,
        reference=CONTROL,
        torch=torch.__version__,
        source=sha(__file__),
        arithmetic=sha(ordered_fp32.__file__),
        blocks=[],
        complete=False,
    )
    start = time.monotonic()
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=args.workers) as pool:
        files = {
            k: stack.enter_context(safe_open(str(args.model / k), framework="pt", device="cpu"))
            for k in set(index.values())
        }
        lock = Lock()

        @lru_cache(maxsize=4096)
        def fetch(k):
            with lock:
                return files[index[k]].get_tensor(k)

        table = fetch("tok_embeddings.weight")
        streams = {
            k: table[p + info["tokens"][k][:-1]][:, None, :].repeat(1, 3, 1) for k, (_, p) in CASES.items()
        }
        for i, kind, moe in layout.layers():
            fetch.cache_clear()
            prefix = f"layers.{i}."
            path = args.control / f"layer-{i:02}.json"
            require(sha(path) == info["traces"][str(i)], "Changed layer trace")
            expected = read(path)
            values = prepared({k: fetch(k) for k in core if k.startswith(prefix)})
            if moe:
                for k in experts[i, 0]:
                    name, _ = weights.unpack_key(k)
                    values[name] = ExpertRows(fetch, name)

            with ordered_fp32.ordered_block(values) as gains:
                jobs = {
                    k: pool.submit(forward, values, prefix, kind, moe, x, len(CASES[k][1]))
                    for k, x in streams.items()
                }
                results = {k: job.result() for k, job in jobs.items()}
            failures = []
            for case, (output, trace) in results.items():
                for j, (a, b) in enumerate(zip(expected[case]["trace"], trace, strict=True)):
                    for field in a.keys() | b.keys():
                        if a.get(field) != b.get(field):
                            failures.append(dict(case=case, decision=j + 1, field=field))
                streams[case] = output
            report["blocks"].append(
                dict(
                    layer=i,
                    kind=kind,
                    moe=moe,
                    writers=len(gains),
                    rows=sum(map(len, streams.values())),
                    failures=failures,
                )
            )
            report["seconds"] = time.monotonic() - start
            save(args.out / "summary.json", report)
            print(i, round(report["seconds"], 1), failures[:3], flush=True)
            require(not failures, "Diverged from pinned serial CPU trace")
        hidden = args.control / "hidden.safetensors"
        require(sha(hidden) == info["hidden_sha256"], "Changed hidden control")
        ref = load_file(str(hidden))
        with ordered_fp32.ordered_block({}):
            for k, x in streams.items():
                y = cpu.wide_read(
                    x,
                    fetch("wide_residual_readout.read_logit"),
                    fetch("norm.weight"),
                    layout.config()["norm_eps"],
                )
                require(fingerprint(y) == fingerprint(ref[k]), "Changed vocabulary input")
    require(inventory(args.model, plan, verify=False) == stamps, "Checkpoint changed")
    report.update(complete=True, hidden=info["hidden_sha256"])
    save(args.out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "plan", "control", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--ntfs", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    run(parser.parse_args())
