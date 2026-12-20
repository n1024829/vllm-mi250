"""Offline teacher-forced differential for the complete Nano text target.

Run from the project root with PYTHONPATH=.:nano. The local CPU and the two
adapter paths consume the original prompt and the same frozen continuation.
A prefix comparison is diagnostic only, never an autoregressive GPU pass.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import torch
from safetensors import safe_open

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint, sub
from vllm_cdna2.models.mistral5_nano import layout, model, sparse, weights
from vllm_cdna2.models.mistral5_nano.nano_full import (
    CASES,
    compare,
    inventory,
    layer_observer,
    require,
)
from vllm_cdna2.models.mistral5_nano.nano_transfer import PLAN_SHA256, check_plan


class Decoded(fast.MXLinear):
    """Reuse this layer's decoded FP32 tiles while preserving the tile boundaries."""

    def tiles(self):
        return iter(self.cached)


def prepared(raw):
    result = fast.prepare(raw)
    for k, value in result.items():
        if isinstance(value, fast.MXLinear):
            cached = Decoded(value.raw, value.codes, value.variant)
            object.__setattr__(cached, "cached", tuple(value.tiles()))
            result[k] = cached
        elif isinstance(value, fast.BFLinear):
            result[k] = fast.BFLinear(value.weight.float())
    return result


class ExpertRows:
    """Lazy expert dimension so the full checkpoint need not fit in RAM."""

    def __init__(self, fetch, key):
        self.fetch, self.key = fetch, key

    def __getitem__(self, i):
        return self.fetch(self.key.replace(".experts.", f".experts.{i}."))


def pools(kind, start, end, cache):
    if kind == "M":
        if cache is None:
            cache = torch.zeros(2, 3, 16896, dtype=cpu.BF), torch.zeros(2, 24, 64, 128)
        meta = SimpleNamespace(
            non_spec_state_indices_tensor=torch.tensor([1]),
            non_spec_query_start_loc=torch.tensor([0, end - start]),
            non_spec_token_indx=None,
            spec_state_indices_tensor=None,
            has_initial_state=torch.tensor([start > 0]),
        )
        return cache, meta
    if kind == "*":
        if cache is None:
            cache = sparse.Paged(torch.zeros(2, 32, 660, dtype=torch.uint8), False)
        return cache, sparse.Batch(
            torch.tensor([[1]], dtype=torch.int32),
            torch.arange(32 + start, 32 + end),
            torch.zeros(end - start, dtype=torch.int32),
            torch.arange(start + 1, end + 1, dtype=torch.int32),
            end,
        )
    return None, None


def equal_state(kind, old, new, end):
    if kind == "M":
        return torch.equal(old.conv, new[0][1]) and torch.equal(old.memory, new[1][1])
    if kind == "*":
        index = torch.cat([new.keys[1, :end], new.scales[1, :end, None].view(torch.uint8)], -1)
        return torch.equal(old.kv[:end], new.kv[1, :end]) and torch.equal(old.index[:end], index)
    return True


def layer(i, kind, moe, fetch, names, experts, cfg, streams, lengths, modes, workers=1):
    prefix = f"layers.{i}."
    values = prepared({k: fetch(k) for k in names if k.startswith(prefix)})
    ref = sub(values, prefix)
    if moe:
        for name in experts[i, 0]:
            key, expert = weights.unpack_key(name)
            require(expert == 0, "Expected expert zero as template")
            values[key] = ExpertRows(fetch, key)

    @torch.inference_mode()
    def evaluate(case):
        paths = streams[case]
        # Only immutable weight tiles are shared between prompts.
        bank = weights.Bank("cpu", 0, 1, False)
        bank.values = values
        size = lengths[case]
        results, expected_routes, snapshots = [], [], {}

        def selected(ids):
            expected_routes.append(ids)
            return {k.removeprefix(prefix): fetch(k) for e in ids for k in experts[i, e]}

        state = target.SparseHistory(32, cfg["dsa"]) if kind == "*" else None
        for n, x in enumerate(paths["reference"].split(1), 1):
            y, state = target.block(x, ref, cfg, kind, moe, state, selected)
            results.append(y)
            if n >= size:
                if kind == "M":
                    snapshots[n] = state
                elif kind == "*":
                    snapshots[n] = SimpleNamespace(index=state.index[:n].clone(), kv=state.kv[:n].clone())
        paths["reference"] = torch.cat(results)
        row = dict(reference=[fingerprint(x) for x in paths["reference"]], routes=expected_routes)
        for mode in modes:
            bank.serial_projections = mode == "serial"
            routes, trace = [], []
            record = layer_observer(trace)

            def observe(p, kind, outputs, ids, cache, meta):
                if ids is not None:
                    routes.extend(ids.tolist())
                if mode == "serial":
                    record(p, kind, outputs, ids, cache, meta)

            bank.observer = observe
            pieces, cache, states = [], None, {}
            x = paths[mode]
            end = 0
            for chunk in (x[:size], *x[size:].split(1)):
                if not len(chunk):
                    continue
                cache, meta = pools(kind, end, end + len(chunk), cache)
                pieces.append(model.block(bank, prefix, kind, moe, chunk, cache, meta, lambda a: a))
                end += len(chunk)
                if end in snapshots:
                    states[end] = equal_state(kind, snapshots[end], cache, end)
            paths[mode] = torch.cat(pieces)
            expected = paths["reference"][:end]
            diff = (paths[mode] != expected).flatten(1).sum(1)
            row[mode] = dict(
                changed=diff.tolist(),
                states=states,
                route_differences=sum(a != b for a, b in zip(routes, expected_routes[:end], strict=True)),
                max_abs=float((paths[mode].float() - expected.float()).abs().max()),
            )
            if mode == "serial":
                row["trace"] = trace
        return case, row

    if workers == 1:
        return dict(map(evaluate, streams))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(evaluate, streams))


def run(args):
    require(not torch.cuda.is_available(), "Run on CPU")
    torch.set_num_threads(args.threads)
    plan = check_plan(args.plan.read_bytes(), (args.model / "config.json").read_bytes())
    require(sha(args.reference) == args.sha256, "Changed frozen results")
    frozen = read(args.reference)
    require(
        frozen["prompts"] == digest(CASES)
        and frozen["status"] == "complete"
        and not frozen["device_execution"]
        and frozen["plan"] == PLAN_SHA256
        and frozen["revision"] == plan["revision"],
        "Wrong comparison",
    )
    compare(frozen["cases"], frozen["cases"])
    args.out.mkdir(parents=True)
    inventory(args.model, plan, verify=True)
    print("checkpoint verified", flush=True)
    index = read(args.model / "consolidated.safetensors.index.json")["weight_map"]
    core, experts = target.text_plan(index)
    require(
        set(index.values()) <= set(plan["files"])
        and len(set(index.values())) == 4
        and set(dict(layout.schema()))
        == {
            **core,
            **{k: None for g in experts.values() for k in g},
            "tok_embeddings.weight": None,
            "output.weight": None,
        }.keys(),
        "Unexpected target inventory",
    )
    cfg = layout.config()
    start = time.monotonic()
    modes = ("batched", "serial")
    with ExitStack() as stack, torch.inference_mode():
        # pread avoids committing a private 59 GiB mapping on Windows.
        files = {
            name: stack.enter_context(
                safe_open(str(args.model / name), framework="pt", device="cpu", backend="pread")
            )
            for name in set(index.values())
        }
        lock = Lock()

        @lru_cache(maxsize=4096)
        def fetch(k):
            with lock:
                return files[index[k]].get_tensor(k)

        streams, lengths = {}, {}
        embedding = fetch("tok_embeddings.weight")
        for name, (_, prompt) in CASES.items():
            lengths[name] = len(prompt)
            indices = prompt + frozen["cases"][name]["tokens"][:-1]
            x = embedding[indices][:, None, :].repeat(1, 3, 1)
            streams[name] = dict(reference=x, serial=x, batched=x)
        first = {m: {} for m in modes}
        layers = list(target.layer_plan(cfg))
        require(layers == list(layout.layers()), "Mismatched layer index")
        for i, kind, moe in layers:
            fetch.cache_clear()
            rows = layer(i, kind, moe, fetch, core, experts, cfg, streams, lengths, modes, args.workers)
            save(args.out / f"layer-{i:02}.json", rows)
            for case, stats in rows.items():
                for m in modes:
                    s = stats[m]
                    if any(s["changed"]) or s["route_differences"] or not all(s["states"].values()):
                        first[m].setdefault(case, i)
            print(i, round(time.monotonic() - start, 1), first, flush=True)
        out = fetch("output.weight")
        results = {}
        for name, paths in streams.items():
            ref, serial = paths["reference"], paths["serial"]
            same = torch.equal(ref, serial)

            def norm(x):
                return cpu.wide_read(
                    x, fetch("wide_residual_readout.read_logit"), fetch("norm.weight"), cfg["norm_eps"]
                )

            def score(hidden):
                logits = vocab.logits(hidden[None], out).float().flatten()
                require(len(logits) == 262144 and torch.isfinite(logits).all(), "Invalid readout")
                return logits

            def describe(logits, j):
                scores = logits.log_softmax(0)
                top = scores.topk(2)
                r = frozen["cases"][name]
                return dict(
                    ids=top.indices.tolist(),
                    scores=top.values.tolist(),
                    matched=int(top.indices[0]) == r["tokens"][j],
                    delta=float(scores[r["tokens"][j]]) - r["scores"][j],
                )

            # Compare all 262144 logits, including the close runner-up on JSON.
            cases, original, unequal = [], [], []
            start_row = lengths[name] - 1
            for j, (h, new, old) in enumerate(
                zip(
                    ref[start_row:], norm(serial)[start_row:], norm(paths["batched"])[start_row:], strict=True
                )
            ):
                logits = score(norm(h[None])[0])
                check = score(new)
                unequal.append(int((check != logits).sum()))
                cases.append(describe(check, j))
                original.append(describe(score(old), j))
            results[name] = dict(same_hidden=same, positions=cases, batched=original, unequal_logits=unequal)
            save(args.out / f"{name}.json", results[name])
            print(name, "logits checked", sum(unequal), flush=True)
    positions = [p for r in results.values() for p in r["positions"]]
    save(
        args.out / "summary.json",
        dict(
            cpu_only=True,
            teacher_forced=True,
            first=first,
            cases=results,
            layers=len(layers),
            matched=sum(p["matched"] for p in positions),
            decisions=len(positions),
            tokens={k: v["tokens"] for k, v in frozen["cases"].items()},
            plan=PLAN_SHA256,
            reference_cases=digest(frozen["cases"]),
            traces={str(i): sha(args.out / f"layer-{i:02}.json") for i, _, _ in layers},
            max_frozen_gap=max(abs(p["delta"]) for p in positions),
            torch=torch.__version__,
            source=sha(__file__),
            reference=args.sha256,
            seconds=time.monotonic() - start,
        ),
    )
    require(
        not first["serial"] and not any(any(x["unequal_logits"]) for x in results.values()),
        "Serial adapter and local CPU reference differ",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "plan", "reference", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--workers", type=int, default=5)
    run(cli.parse_args())
