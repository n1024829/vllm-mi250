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
from vllm_cdna2.models.mistral5_flash import MAX_ALIGNED_POSITIONS, history, real_draft, replay, verification
from vllm_cdna2.models.mistral5_flash.mi210 import _error


def inputs(root, folder, expected, *, include_draft=False):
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
    if not include_draft:
        weights = {k: weights[k] for k in store.VOCAB}
    return cfg, weights, bank, trace, hidden


def check_ranges(bank, trace):
    if bank.fetched or {p.name: h for p, h in bank.verified.items()} != trace["ranges"]:
        raise ValueError("Changed Flash target ranges")


def _pinned_step(model, token, position, observe):
    """Rebuild from the target input alone. The manifest is checked after every position."""
    from vllm_cdna2.models.mistral5_flash.pinned_cpu import PinnedCPU

    if position != model.position or not 0 <= token < len(model.embedding):
        raise ValueError("Noncausal Flash position or invalid input ID")
    x = model.embedding[token].view(1, 1, -1).repeat(1, 3, 1)
    routes = {}
    for i, kind, moe in target.layer_plan(model.cfg):
        layer = model.core.layer(i)
        if ("gate.weight" in layer) != moe:
            raise ValueError(f"Wrong layer layout at layer {i}")

        def select(ids, layer_id=i):
            routes[str(layer_id)] = ids
            return ids, model.bank.selected(layer_id, ids)

        _, state = model.states[i]
        x, state = history._control(
            x, layer, model.cfg, kind, moe, state, select if moe else None, ops=PinnedCPU
        )
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite CPU residual at {position}.{i}")
        model.states[i] = (None, state)
        observe(i, x, routes.get(str(i)))
    hidden = cpu.wide_read(
        x,
        model.core.get("wide_residual_readout.read_logit"),
        model.core.get("norm.weight"),
        model.cfg["norm_eps"],
    )
    model.position += 1
    return hidden, digest(routes)


def capture(inputs, output, manifest, *, pinned=False):
    cfg, weights, bank, trace, hidden = inputs
    if pinned and len(trace["rows"]) > MAX_ALIGNED_POSITIONS:
        raise ValueError("Pinned CPU capture supports at most ten positions")
    model = history.Flash(bank, cfg, weights["tok_embeddings.weight"])
    values = {}
    for position, row in enumerate(trace["rows"]):

        def observe(layer, streams, ids, pos=position):
            values[f"{pos}.{layer}"] = streams.clone()
            if ids is not None:
                values[f"{pos}.{layer}.ids"] = torch.tensor(ids)

        if pinned:
            h, routes = _pinned_step(model, row["input_id"], position, observe)
        else:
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


def generate(data, reference, mode, *, draft_controls=None):
    from vllm_cdna2.models.mistral5_flash.ordered import backend

    cfg, weights, bank, trace, hidden = data
    if mode == "aligned" and len(trace["rows"]) > MAX_ALIGNED_POSITIONS:
        raise ValueError("Aligned Flash replay currently covers at most ten positions")
    ops = cpu if mode == "cpu" else backend(mode)
    device = torch.device("cpu") if ops is cpu else ops.state
    transfer = (lambda t: t) if ops is cpu else ops.transfer
    if ops is not cpu:
        if torch.cuda.mem_get_info()[0] < 16 << 30:
            raise ValueError("Insufficient Flash streaming headroom")
        torch.cuda.reset_peak_memory_stats()
    head = transfer({"output.weight": weights["output.weight"]})["output.weight"]
    live = None
    if draft_controls is not None:
        if mode not in ("cpu", "aligned"):
            raise ValueError("Live draft requires CPU or aligned target execution")
        checks, expected_depths = draft_controls
        draft_ops = cpu if ops is cpu else backend("aligned")
        required = sum(t.nbytes for k, t in weights.items() if k != "output.weight") + (8 << 30)
        if ops is not cpu and torch.cuda.mem_get_info()[0] < required:
            raise ValueError("Insufficient Flash draft headroom")
        draft_weights = weights if ops is cpu else draft_ops.transfer(weights | {"output.weight": head})
        live = verification.LiveDraft(
            trace["prompt_ids"], len(trace["rows"]), draft_weights, cfg, checks, ops=draft_ops
        )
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
        scores = None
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
        if live is not None:
            live.observe(h, scores)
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
    if live is not None:
        depths = live.finish(tokens)
        if digest(depths) != expected_depths:
            raise ValueError("Changed live verification rounds or fallback counts")
        report["live_draft"] = dict(depths=depths, peaks=checks.peaks)
        if ops is not cpu:
            calls = draft_ops.report()["dispatch"]
            proposed = sum(row["summary"]["proposed"] for row in depths.values())
            if any(calls[k] != proposed for k in ("vocabulary", "attention", "gate", "experts")):
                raise ValueError("Incomplete streamed draft dispatch")
            report["live_draft"]["dispatch"] = calls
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
    parser.add_argument(
        "--mode",
        required=True,
        choices=["capture", "capture-pinned", "cpu", "ordered", "assisted", "aligned"],
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--draft-reference", type=Path)
    parser.add_argument("--draft-sha256")
    args = parser.parse_args()
    controls = None
    if args.draft_reference is not None or args.draft_sha256 is not None:
        if args.mode not in ("cpu", "aligned"):
            parser.error("Use CPU or aligned execution for live draft verification")
        controls = real_draft.controls(args.draft_reference, args.draft_sha256, args.manifest)
    if args.output.exists():
        parser.error("Use a fresh private output")
    data = inputs(args.root, args.history, args.manifest, include_draft=controls is not None)
    if args.mode in ("capture", "capture-pinned"):
        return capture(data, args.output, args.manifest, pinned=args.mode == "capture-pinned")
    if not args.reference or not args.sha256 or sha(args.reference) != args.sha256:
        parser.error("Expected verified CPU layer reference")
    from safetensors import safe_open

    with safe_open(str(args.reference), framework="pt", device="cpu") as f:
        if f.metadata() != {"manifest": args.manifest}:
            raise ValueError("Layer reference belongs to another history")
    reference = load_file(str(args.reference), device="cpu")
    result = generate(data, reference, args.mode, draft_controls=controls)
    if controls is not None:
        result["live_draft"]["reference"] = args.draft_sha256
    save(args.output, dict(result, manifest=args.manifest, reference=args.sha256))


if __name__ == "__main__":
    main()
