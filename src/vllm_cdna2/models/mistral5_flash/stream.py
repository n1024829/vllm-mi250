"""Private, offline Flash target generation. Compare against a separately verified CPU trace."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5_flash import history, replay
from vllm_cdna2.models.mistral5_flash.mi210 import _error


def inputs(root, folder, expected):
    report = folder / "manifest.json"
    tensor = folder / "history.safetensors"
    if sha(report) != expected:
        raise ValueError("Changed Flash manifest")
    trace = read(report)
    if sha(tensor) != trace["hidden_sha256"]:
        raise ValueError("Changed Flash hidden rows")
    hidden = load_file(str(tensor), device="cpu")["hidden"]
    cfg, weights, manifest = store.load(root, "flash")
    bank = target.TargetBank(root, "flash", cap=0)
    replay.validate(trace, hidden, cfg, weights, manifest, bank.lock)
    return cfg, {k: weights[k] for k in store.VOCAB}, bank, trace, hidden


def check_ranges(bank, trace):
    if bank.fetched or {p.name: h for p, h in bank.verified.items()} != trace["ranges"]:
        raise ValueError("Changed Flash target ranges")


def capture(inputs, output, manifest):
    cfg, weights, bank, trace, hidden = inputs
    model = history.Flash(bank, cfg, weights["tok_embeddings.weight"])
    values = {}
    for position, row in enumerate(trace["rows"]):

        def observe(layer, streams, ids, pos=position):
            values[f"{pos}.{layer}"] = streams.clone()
            if ids is not None:
                values[f"{pos}.{layer}.ids"] = torch.tensor(ids)

        h, routes = model.step(row["input_id"], position, observe=observe)
        if not torch.equal(h, hidden[position : position + 1]) or routes != row["routes"]:
            raise ValueError(f"CPU trace mismatch at {position}")
        print("Verified CPU position", position, flush=True)
    check_ranges(bank, trace)
    save_file(values, str(output), metadata={"manifest": manifest})
    print("Layer reference SHA256", sha(output), flush=True)


def check_route(label, ids, expected, errors):
    """Report where the route changed before loading any experts for the layer."""
    if ids == expected:
        return
    change = "order" if sorted(ids) == sorted(expected) else "membership"
    first = next((i for i, err in enumerate(errors) if err["max_abs"] != 0), None)
    peak = max((err["relative_l2"] for err in errors), default=0.0)
    raise ValueError(
        f"Streamed route mismatch at {label} ({change}), "
        f"first changed residual index {first}, preceding peak relative L2 {peak}"
    )


def generate(data, reference, mode):
    from vllm_cdna2.models.mistral5_flash.ordered import backend

    cfg, weights, bank, trace, hidden = data
    if mode == "aligned" and len(trace["rows"]) > 8:
        raise ValueError("Aligned Flash replay currently covers at most eight positions")
    ops = cpu if mode == "cpu" else backend(mode)
    device = torch.device("cpu") if ops is cpu else ops.state
    transfer = (lambda t: t) if ops is cpu else ops.transfer
    if ops is not cpu:
        if torch.cuda.mem_get_info()[0] < 16 << 30:
            raise ValueError("Insufficient Flash streaming headroom")
        torch.cuda.reset_peak_memory_stats()
    head = transfer({"output.weight": weights["output.weight"]})["output.weight"]
    core = history.Core(bank)
    plan = list(target.layer_plan(cfg))
    states = {i: [] if kind == "*" else None for i, kind, _ in plan}
    tokens = list(trace["prompt_ids"])
    results = []
    for pos, row in enumerate(trace["rows"]):
        if tokens[pos] != row["input_id"]:
            raise ValueError(f"Wrong autoregressive input at position {pos}")
        x = weights["tok_embeddings.weight"][tokens[pos]].to(device).view(1, 1, -1).repeat(1, 3, 1)
        routes = {}
        errors = []
        loaded = 0
        for i, kind, moe in plan:
            label = f"{pos}.{i}"
            raw = core.layer(i)
            loaded += sum(t.nbytes for t in raw.values())
            layer = transfer(raw)

            def select(ids, layer_id=i, key=label):
                nonlocal loaded
                expected = reference[key + ".ids"].tolist()
                if ids != expected and mode == "aligned":
                    print(f"Gate margins at {key} {ops.last_margins()}", flush=True)
                check_route(key, ids, expected, errors)
                routes[str(layer_id)] = ids
                local = bank.selected(layer_id, ids)
                loaded += sum(t.nbytes for t in local.values())
                return ids, transfer(local)

            x, states[i] = history._control(
                x, layer, cfg, kind, moe, states[i], select if moe else None, ops=ops
            )
            if x.device != device:
                raise ValueError("Unexpected residual device")
            err = _error(f"layer {label}", x, reference[label])
            if err["max_abs"] and not any(prev["max_abs"] for prev in errors):
                print(f"First residual difference at {label} {err}", flush=True)
            errors.append(err)
            del raw, layer
        if digest(routes) != row["routes"]:
            raise ValueError(f"Changed route history at {pos}")
        h = getattr(ops, "arithmetic", cpu).wide_read(
            x,
            core.get("wide_residual_readout.read_logit").to(device),
            core.get("norm.weight").to(device),
            cfg["norm_eps"],
        )
        result = dict(
            position=pos,
            layers=len(errors),
            routed_layers=len(routes),
            layer_bytes=loaded,
            max_layer_l2=max(e["relative_l2"] for e in errors),
            max_layer_abs=max(e["max_abs"] for e in errors),
            hidden=_error(f"hidden {pos}", h, hidden[pos : pos + 1]),
        )
        if pos + 1 >= len(trace["prompt_ids"]):
            scores = vocab.logits(h, head) if ops is cpu else ops.logits(h, head)
            predicted = int(scores.argmax())
            if predicted != row["token"]:
                raise ValueError(f"Streamed greedy mismatch at {pos}")
            expected = vocab.logits(hidden[pos : pos + 1], weights["output.weight"])
            result["logits"] = _error("logits", scores, expected)
            result["logprob_error"] = abs(float(scores[0].log_softmax(0)[predicted]) - row["reference"])
            if not result["logprob_error"] <= 0.1:
                raise ValueError(f"Streamed score mismatch at {pos}")
            tokens.append(predicted)
        results.append(result)
        print("Verified streamed position", pos, flush=True)
    if tokens != trace["tokens"]:
        raise ValueError("Incomplete Flash generation")
    check_ranges(bank, trace)
    report = dict(
        mode=mode,
        torch=str(torch.__version__),
        positions=results,
        decisions=len(tokens) - len(trace["prompt_ids"]),
        serving=False,
        acceptance_measured=False,
    )
    if ops is not cpu:
        report.update(ops.report())
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", required=True, choices=["capture", "cpu", "ordered", "assisted", "aligned"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh private output")
    data = inputs(args.root, args.history, args.manifest)
    if args.mode == "capture":
        return capture(data, args.output, args.manifest)
    if not args.reference or not args.sha256 or sha(args.reference) != args.sha256:
        parser.error("Expected verified CPU layer reference")
    from safetensors import safe_open

    with safe_open(str(args.reference), framework="pt", device="cpu") as f:
        if f.metadata() != {"manifest": args.manifest}:
            raise ValueError("Layer reference belongs to another history")
    reference = load_file(str(args.reference), device="cpu")
    result = generate(data, reference, args.mode)
    save(args.output, dict(result, manifest=args.manifest, reference=args.sha256))


if __name__ == "__main__":
    main()
