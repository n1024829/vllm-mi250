"""Independent long-history readout and first-divergence diagnostics on CPU."""

import argparse
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_nano import layout, mtp_replay, reference_4k, rollback
from vllm_cdna2.models.mistral5_nano.nano_full import CAP, CASES, compare, require

HIDDEN = "06813e5e791d037f364e680bc87d0c905b0ff9eca4ad21f64d2ec46285c6e980"


def project(hidden, weight, *, tile=1024):
    """Stream BF16 vocabulary tiles once across all prompts, accumulating in FP64."""
    require(
        type(tile) is int
        and 1 <= tile <= 4096
        and hidden.ndim == weight.ndim == 2
        and hidden.device.type == weight.device.type == "cpu"
        and hidden.dtype == weight.dtype == torch.bfloat16
        and 0 < hidden.size(1) == weight.size(1)
        and len(hidden) > 0
        and len(weight) >= 2,
        "Expected CPU BF16 hidden and vocabulary rows",
    )
    x = hidden.double()
    best = x.new_full((len(x),), -torch.inf)
    runner = best.clone()
    z = best.clone()
    ids = torch.zeros(len(x), dtype=torch.long)
    for start in range(0, len(weight), tile):
        logits = x @ weight[start : start + tile].double().T
        require(torch.isfinite(logits).all(), "Nonfinite independent readout")
        peak, idx = logits.max(1)
        # Store the log partition relative to the running maximum. Subtract
        # before summing, so even a huge common logit cannot erase a tie.
        new_best = torch.maximum(best, peak)
        logits.sub_(new_best[:, None])
        z = torch.logaddexp(z + (best - new_best), torch.logsumexp(logits, dim=1))
        # Visit in vocabulary order. An equal maximum leaves the lower ID in place.
        ids = torch.where(peak > best, idx + start, ids)
        logits.scatter_(1, idx[:, None], -torch.inf)
        runner = torch.maximum(runner, torch.maximum(torch.minimum(best, peak), logits.amax(1) + new_best))
        best = new_best
    return ids, -z, best - runner


def audit(hidden, weight, expected):
    """Project exactly the rows that predicted the sealed decisions, starting at the final prompt row."""
    count = reference_4k.DECISIONS
    require(set(hidden) == set(expected) == set(CASES), "Unexpected history inventory")
    rows = []
    for name, (_, prompt) in CASES.items():
        h = hidden[name]
        require(
            len(expected[name]["tokens"]) == count
            and h.shape == (len(prompt) - 1 + count, weight.size(1))
            and h.dtype == torch.bfloat16
            and torch.isfinite(h).all(),
            "Incomplete Nano history",
        )
        rows.append(h[len(prompt) - 1 :])
    ids, logprobs, margins = project(torch.cat(rows), weight)
    observed = {}
    stats = {}
    for i, name in enumerate(CASES):
        sl = slice(i * count, (i + 1) * count)
        tokens = ids[sl].tolist()
        observed[name] = dict(
            tokens=tokens, scores=logprobs[sl].tolist(), finish="stop" if tokens[-1] == 2 else "length"
        )
        errors = (logprobs[sl] - torch.tensor(expected[name]["scores"], dtype=torch.double)).abs()
        gaps = margins[sl]
        stats[name] = dict(
            prefix_max_nat=float(errors[:CAP].max()),
            suffix_max_nat=float(errors[CAP:].max()),
            largest_error_decision=1 + int(errors.argmax()),
            minimum_margin=float(gaps.min()),
            closest_decision=1 + int(gaps.argmin()),
        )
    compare(observed, expected, cap=count)
    return stats


@torch.inference_mode()
def readout(root, kit, capture):
    revision, expected = mtp_replay.locked(kit)
    path = capture / "hidden.safetensors"
    require(sha(path) == HIDDEN, "Changed M2.2 capture")
    hidden = load_file(str(path), device="cpu")
    _, weights, manifest = store.load(root, "nano")
    matrix = weights["output.weight"]
    require(manifest["revision"] == revision and matrix.shape == (262144, 3072), "Wrong Nano head")
    return dict(
        reference=mtp_replay.EXTENDED,
        history=HIDDEN,
        draft=digest(manifest),
        decisions=len(CASES) * reference_4k.DECISIONS,
        cases=audit(hidden, matrix, expected),
    )


def fingerprint(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def first_change(left, right, prompt):
    """Compare two serial target-1 traces. A memory mismatch alone cannot prove decay drift."""
    layers = list(layout.layers())
    require(len(left) == len(right) == len(layers) * reference_4k.DECISIONS, "Incomplete serial traces")
    first = None
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        step, offset = divmod(index, len(layers))
        i, kind, moe = layers[offset]
        n = 1 if step else prompt
        fields = ("conv", "memory") if kind == "M" else ("kv", "keys", "scales") if kind == "*" else ()
        for row in (a, b):
            routes = row["routes"]
            require(
                type(row["layer"]) is int
                and row["layer"] == i
                and isinstance(row["residual"], list)
                and len(row["residual"]) == n
                and all(map(fingerprint, row["residual"]))
                and all(fingerprint(row[key]) for key in fields)
                and isinstance(routes, list)
                and len(routes) == (n if moe else 0)
                and all(
                    len(ids) == 10
                    and len(set(ids)) == 10
                    and all(type(t) is int and 0 <= t < 512 for t in ids)
                    for ids in routes
                ),
                "Invalid layer trace",
            )
        changes = [key for key in (*fields, "routes", "residual") if a[key] != b[key]]
        if changes and first is None:
            first = dict(decision=step + 1, layer=i, fields=changes)
    return first


def checked_control(folder, identity, expected):
    states = rollback.controls(folder, identity)
    result = read(folder / "result.json")
    require(set(result["traces"]) == set(CASES), "Unexpected trace inventory")
    for tag in ("trace", "long-0", "long-1"):
        rows = {name: read(folder / f"{tag}-{name}.json") for name in CASES}
        require(
            all(
                all(type(x) is int for x in row["tokens"])
                and all(type(x) in (int, float) for x in row["scores"])
                for row in rows.values()
            ),
            "Invalid serial values",
        )
        errors = compare(rows, expected, cap=reference_4k.DECISIONS)
        if tag != "trace":
            recorded = result["passes"][int(tag[-1])]
            signature = digest({n: [r["tokens"], r["scores"], r["finish"]] for n, r in rows.items()})
            require(
                recorded["digest"] == signature and digest(recorded["errors"]) == digest(errors),
                "Inconsistent serial pass",
            )
    return states


def traces(reference, candidate, identity, kit=Path("tests/fixtures/nano-4k")):
    require(
        fingerprint(identity) and not (reference / "result.json").samefile(candidate / "result.json"),
        "Need distinct serial runs and kit identity",
    )
    _, expected = mtp_replay.locked(kit)
    left, right = [checked_control(folder, identity, expected) for folder in (reference, candidate)]
    return dict(
        identity=identity,
        reference_sha256=sha(reference / "result.json"),
        candidate_sha256=sha(candidate / "result.json"),
        first_change={
            name: first_change(left[name], right[name], len(prompt)) for name, (_, prompt) in CASES.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for fn, keys in ((readout, ("root", "kit", "capture")), (traces, ("reference", "candidate", "identity"))):
        sub = modes.add_parser(fn.__name__)
        if fn is traces:
            sub.add_argument("--kit", type=Path, default=Path("tests/fixtures/nano-4k"))
        sub.set_defaults(fn=fn)
        for key in keys:
            sub.add_argument(key, type=str if key == "identity" else Path)
        sub.add_argument("output", type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output.exists():
        parser.error("Use a fresh private output")
    torch.set_num_threads(2)
    fn = args.pop("fn")
    data = fn(**args)
    save(
        output,
        dict(
            cpu_only=True, diagnostic=fn.__name__, source=sha(__file__), torch=str(torch.__version__), **data
        ),
    )
    if fn is traces and any(data["first_change"].values()):
        raise SystemExit("Changed serial history")
