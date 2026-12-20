"""CPU-only differential under the torch and BLAS libraries from the pinned image."""

import argparse
import time
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5_nano import layout
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, compare, inventory, require
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256, check_plan
from vllm_cdna2.models.mistral5_nano.parity import layer


def difference(cases, frozen):
    compare(frozen, frozen)
    require(set(cases) == set(frozen), "Missing prompts")
    bad = []
    for name, rows in cases.items():
        ref = frozen[name]
        for i, (row, token, score) in enumerate(zip(rows, ref["tokens"], ref["scores"], strict=True), 1):
            if row["ids"][0] != token or abs(row["scores"][0] - score) > 0.10:
                bad.append(dict(case=name, position=i, expected=token, score=score, **row))
    return bad


def verify_files(args, plan):
    # Windows can hash the same NTFS files much faster than WSL over /mnt/c.
    # Only use a local receipt with the same size, nanosecond mtime and file ID.
    now = inventory(args.model, plan, verify=args.ntfs is None)
    if args.ntfs:
        receipt = read(args.ntfs)
        require(
            receipt["plan"] == PLAN_SHA256
            and set(receipt["files"]) == set(now)
            and str(args.model.resolve()).startswith("/mnt/c/"),
            "Different checkpoint",
        )
        for name, (size, ns, ino) in receipt["files"].items():
            require(now[name] == [size, ns, ino + 2], "Changed NTFS identity")
    return now


@torch.inference_mode()
def run(args):
    require(not args.out.exists() and not torch.cuda.is_available(), "CPU and fresh output required")
    require(
        torch.__version__ == "2.13.0+rocm10.1.0" and "BLAS_INFO=open," in torch.__config__.show(),
        "Expected the original torch build with OpenBLAS",
    )
    torch.set_num_threads(args.threads)
    t = time.monotonic()
    plan = check_plan(args.plan.read_bytes(), (args.model / "config.json").read_bytes())
    require(sha(args.reference) == args.sha256, "Changed archived receipt")
    receipt = read(args.reference)
    require(
        receipt["plan"] == PLAN_SHA256
        and receipt["prompts"] == digest(CASES)
        and receipt["revision"] == plan["revision"]
        and not receipt["device_execution"]
        and receipt["status"] == "complete",
        "Wrong reference",
    )
    frozen = receipt["cases"]
    compare(frozen, frozen)
    stamps = verify_files(args, plan)
    index = read(args.model / "consolidated.safetensors.index.json")["weight_map"]
    require(len(set(index.values())) == 4 and set(index.values()) <= set(plan["files"]), "Bad index")
    core, experts = target.text_plan(index)
    cfg = layout.config()
    args.out.mkdir(parents=True)
    report = dict(
        cpu_only=True,
        teacher_forced=True,
        precise_bf16=False,
        torch=torch.__version__,
        source=sha(__file__),
        threads=args.threads,
        workers=args.workers,
        plan=PLAN_SHA256,
        reference=args.sha256,
        reference_cases=digest(frozen),
        first=dict(serial={}),
        tokens={k: v["tokens"] for k, v in frozen.items()},
        traces={},
        cases={},
        ntfs=sha(args.ntfs) if args.ntfs else None,
    )
    paths = {
        Path(line.split()[-1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "librocm-openblas.so" in line or "libtorch_cpu.so" in line
    }
    require(len(paths) == 2, "Expected two mapped CPU libraries")
    report["runtime"] = {p.name: sha(p) for p in paths}
    print(report["runtime"], torch.backends.cpu.get_cpu_capability(), flush=True)
    with ExitStack() as stack:
        files = {
            k: stack.enter_context(
                safe_open(str(args.model / k), framework="pt", device="cpu", backend="mmap")
            )
            for k in set(index.values())
        }
        lock = Lock()

        @lru_cache(maxsize=4096)
        def fetch(k):
            with lock:
                return files[index[k]].get_tensor(k)

        streams, lengths = {}, {}
        for case, (_, prompt) in CASES.items():
            x = fetch("tok_embeddings.weight")[prompt + frozen[case]["tokens"][:-1]][:, None, :].repeat(
                1, 3, 1
            )
            streams[case] = dict(reference=x, serial=x)
            lengths[case] = len(prompt)
        for i, kind, moe in layout.layers():
            fetch.cache_clear()
            rows = layer(
                i, kind, moe, fetch, core, experts, cfg, streams, lengths, ("serial",), workers=args.workers
            )
            file = args.out / f"layer-{i:02}.json"
            save(file, rows)
            report["traces"][str(i)] = sha(file)
            for k, row in rows.items():
                diff = row["serial"]
                if any(diff["changed"]) or diff["route_differences"] or not all(diff["states"].values()):
                    report["first"]["serial"].setdefault(k, i)
            print(i, round(time.monotonic() - t, 1), report["first"], flush=True)
        fetch.cache_clear()
        out = fetch("output.weight")
        hidden = {}
        for name, paths in streams.items():

            def norm(x):
                return cpu.wide_read(
                    x, fetch("wide_residual_readout.read_logit"), fetch("norm.weight"), cfg["norm_eps"]
                )

            h = norm(paths["serial"])
            ref = torch.cat([norm(x) for x in paths["reference"].split(1)])
            require(torch.equal(h, ref), "Different readout inputs")
            hidden[name] = h
            rows = []
            for j in range(lengths[name] - 1, len(h)):
                scores = vocab.logits(h[j : j + 1], out)[0].float()
                baseline = vocab.logits(ref[j : j + 1], out)[0].float()
                require(
                    len(scores) == 262144 and torch.isfinite(scores).all() and torch.equal(scores, baseline),
                    "Readout mismatch",
                )
                top = scores.log_softmax(0).topk(2)
                rows.append(dict(ids=top.indices.tolist(), scores=top.values.tolist()))
            report["cases"][name] = rows
            print(name, rows[-1], flush=True)
        save_file(hidden, str(args.out / "hidden.safetensors"))
    require(inventory(args.model, plan, verify=False) == stamps, "Checkpoint changed")
    report["hidden_sha256"] = sha(args.out / "hidden.safetensors")
    report["failures"] = difference(report["cases"], frozen)
    report["seconds"] = time.monotonic() - t
    save(args.out / "summary.json", report)
    print(report["failures"], flush=True)
    require(not report["first"]["serial"], "Serial divergence")
    observed = {
        k: dict(
            tokens=[r["ids"][0] for r in v],
            scores=[r["scores"][0] for r in v],
            finish="stop" if v[-1]["ids"][0] == 2 else "length",
        )
        for k, v in report["cases"].items()
    }
    print(compare(observed, frozen))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "plan", "reference", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--ntfs", type=Path)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--threads", type=int, default=1)
    run(cli.parse_args())
