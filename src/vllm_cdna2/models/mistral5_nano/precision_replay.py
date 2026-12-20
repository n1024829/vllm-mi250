"""Replay the traced FP64 accumulation diagnostic on the same frozen CPU histories.

Use a separate output directory. A local match cannot issue a target receipt.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5_nano import layout, model, stable, weights
from vllm_cdna2.models.mistral5_nano.nano_full import (
    CASES,
    compare,
    inventory,
    layer_observer,
    require,
)
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256, check_plan
from vllm_cdna2.models.mistral5_nano.parity import ExpertRows, pools, prepared


def native_conv_silu():
    """Restore just the FP32 four-tap activation in this standalone CPU process."""
    original = model.F.silu

    def wrapped(x, inplace=False):
        if x.dtype == torch.float64 and x.ndim == 2 and x.shape[-1] == 16896:
            require(not inplace and not x.is_cuda, "Expected offline convolution")
            return original(x.float()).double()
        return original(x, inplace=inplace)

    return patch.object(model.F, "silu", wrapped)


@torch.inference_mode()
def block(values, prefix, kind, moe, x, size, stable_cpu=False, precise_gdp=False):
    bank = weights.Bank("cpu", 0, 1, False)
    bank.values = values
    bank.serial_projections = bank.precise_bf16 = True
    bank.stable_cpu = stable_cpu
    bank.precise_gdp = precise_gdp
    trace = []
    bank.observer = layer_observer(trace)
    pieces, cache, end = [], None, 0
    for chunk in (x[:size], *x[size:].split(1)):
        if not len(chunk):
            continue
        cache, meta = pools(kind, end, end + len(chunk), cache)
        pieces.append(model.block(bank, prefix, kind, moe, chunk, cache, meta, lambda a: a))
        end += len(chunk)
    return torch.cat(pieces), trace


def inspect_case(x, case, fetch, hidden_rows):
    scores = []
    start = len(CASES[case][1]) - 1
    if hidden_rows is not None:
        hidden_rows[case] = stable.wide_read(
            x, fetch("wide_residual_readout.read_logit"), fetch("norm.weight"), layout.config()["norm_eps"]
        )
        rows = stable.logits(hidden_rows[case][start:], fetch("output.weight")).double()
    else:
        rows = (
            vocab.logits(
                cpu.wide_read(
                    h[None],
                    fetch("wide_residual_readout.read_logit"),
                    fetch("norm.weight"),
                    layout.config()["norm_eps"],
                ),
                fetch("output.weight"),
            )
            .flatten()
            .float()
            for h in x[start:]
        )
    for row in rows:
        logp = row.log_softmax(0)
        require(len(logp) == 262144 and torch.isfinite(logp).all(), "Invalid readout")
        top = logp.topk(2)
        scores.append(dict(ids=top.indices.tolist(), scores=top.values.tolist()))
    return scores


def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "CPU and fresh output required")
    native_conv = getattr(args, "native_conv_silu", False)
    require(not native_conv or args.stable_cpu, "FP32 activation control requires stable CPU arithmetic")
    torch.set_num_threads(1)
    start = time.monotonic()
    plan = check_plan(args.plan.read_bytes(), (args.model / "config.json").read_bytes())
    require(sha(args.reference) == args.sha256, "Changed reference")
    receipt = read(args.reference)
    require(
        receipt["status"] == "complete"
        and not receipt["device_execution"]
        and receipt["plan"] == PLAN_SHA256
        and receipt["prompts"] == digest(CASES)
        and receipt["revision"] == plan["revision"],
        "Wrong reference",
    )
    expected = receipt["cases"]
    compare(expected, expected)
    inventory(args.model, plan, verify=True)
    index = read(args.model / "consolidated.safetensors.index.json")["weight_map"]
    require(set(index.values()) <= set(plan["files"]) and len(set(index.values())) == 4, "Wrong index")
    core, experts = target.text_plan(index)
    args.out.mkdir(parents=True)
    with ExitStack() as stack, torch.inference_mode(), ThreadPoolExecutor(max_workers=5) as pool:
        if native_conv:
            stack.enter_context(native_conv_silu())
        files = {
            name: stack.enter_context(
                safe_open(
                    str(args.model / name),
                    framework="pt",
                    device="cpu",
                    backend="pread" if os.name == "nt" else "mmap",
                )
            )
            for name in set(index.values())
        }
        lock = Lock()

        @lru_cache(maxsize=4096)
        def fetch(k):
            with lock:
                return files[index[k]].get_tensor(k)

        streams = {}
        for case, (_, prompt) in CASES.items():
            ids = prompt + expected[case]["tokens"][:-1]
            streams[case] = fetch("tok_embeddings.weight")[ids][:, None, :].repeat(1, 3, 1)
        traces, times = {}, {}
        for i, kind, moe in layout.layers():
            before = time.monotonic()
            fetch.cache_clear()
            prefix = f"layers.{i}."
            values = prepared({k: fetch(k) for k in core if k.startswith(prefix)})
            if moe:
                for k in experts[i, 0]:
                    name, _ = weights.unpack_key(k)
                    values[name] = ExpertRows(fetch, name)

            def evaluate(case):
                return block(
                    values,
                    prefix,
                    kind,
                    moe,
                    streams[case],
                    len(CASES[case][1]),
                    args.stable_cpu,
                    args.precise_gdp,
                )

            data = {}
            for case, (output, trace) in zip(CASES, pool.map(evaluate, CASES), strict=True):
                streams[case] = output
                data[case] = dict(trace=trace)
            path = args.out / f"layer-{i:02}.json"
            save(path, data)
            traces[str(i)] = sha(path)
            times[str(i)] = time.monotonic() - before
            print(i, round(time.monotonic() - start, 1), flush=True)
        hidden_rows = {} if args.stable_cpu else None
        results = {case: inspect_case(streams[case], case, fetch, hidden_rows) for case in CASES}
        if hidden_rows is not None:
            save_file(hidden_rows, str(args.out / "hidden.safetensors"))
    observed = {
        k: dict(
            tokens=[x["ids"][0] for x in v],
            scores=[x["scores"][0] for x in v],
            finish="stop" if v[-1]["ids"][0] == 2 else "length",
        )
        for k, v in results.items()
    }
    save(
        args.out / "summary.json",
        dict(
            cases=results,
            seconds=time.monotonic() - start,
            torch=torch.__version__,
            cpu_only=True,
            precise_bf16=True,
            teacher_forced=True,
            traces=traces,
            reference_cases=digest(expected),
            plan=PLAN_SHA256,
            tokens={k: v["tokens"] for k, v in expected.items()},
            source=sha(__file__),
            stable_cpu=args.stable_cpu,
            precise_gdp=args.precise_gdp,
            native_conv_silu=native_conv,
            layer_seconds=times,
            reference_sha256=args.sha256,
            hidden_sha256=sha(args.out / "hidden.safetensors") if args.stable_cpu else None,
        ),
    )
    print(compare(observed, expected))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "plan", "reference", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument(
        "--native-conv-silu", action="store_true", help="Isolate the FP32 convolution activation"
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--stable-cpu", action="store_true", help="Widen the remaining reductions for diagnosis"
    )
    mode.add_argument("--precise-gdp", action="store_true", help="Widen just the recurrent update as well")
    run(cli.parse_args())
