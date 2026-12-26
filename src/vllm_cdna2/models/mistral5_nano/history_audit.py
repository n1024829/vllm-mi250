"""Independent long-history readout and first-divergence diagnostics on CPU."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import mtp_replay, reference_4k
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
def readout(model: Path, kit: Path, capture: Path, output: Path):
    """Audit the original sealed capture using the publisher's untiled BF16 head."""
    require(not torch.cuda.is_available() and not output.exists(), "Use a fresh offline CPU output")
    revision, cases = mtp_replay.locked(kit)
    receipt = read(capture / "capture.json")
    path = capture / "hidden.safetensors"
    require(
        receipt["cpu_only"] is True
        and receipt["revision"] == revision
        and receipt["hidden"] == sha(path) == HIDDEN
        and receipt["cases"] == digest(cases)
        and receipt["reference"] == mtp_replay.EXTENDED
        and receipt["plan"] == mtp_replay.PLAN_SHA256,
        "Unverified Nano histories",
    )
    from vllm_cdna2.models.mistral5_nano import qualification as q

    _, _, identity = q.inputs(kit, model, verify=True)
    file = read(model / "consolidated.safetensors.index.json")["weight_map"]["output.weight"]
    require(file in identity["files"] and Path(file).name == file, "Unverified vocabulary shard")
    with safe_open(str(model / file), framework="pt", device="cpu") as weights:
        head = weights.get_tensor("output.weight")
        require(head.shape == (262144, 3072), "Wrong vocabulary shape")
        stats = audit(load_file(str(path)), head, cases)
    q.worker_inputs(kit, model, identity)
    save(output, dict(hidden=HIDDEN, revision=revision, stats=stats))
    return stats


def capture_target(target, request, prompt, reference):
    """Observe one unpadded graph target request outside timing. Do not retain GPU buffers."""
    from unittest.mock import patch

    require(target.tp == 1 and target.decode_graph.rows == 1, "Expected TP1 target graph")
    original = target.forward
    inputs, positions, outputs = [], [], []

    def measured(input_ids, positions_arg=None, *args, **kwargs):
        pos = kwargs.pop("positions", positions_arg)
        require(input_ids is not None and pos is not None, "Missing input history")
        inputs.append(input_ids.detach().clone())
        positions.append(pos.detach().clone())
        result = original(input_ids, pos, *args, **kwargs)
        outputs.append(result.detach().clone())
        return result

    with patch.object(target, "forward", measured):
        row = request()
    expected = list(prompt) + reference["tokens"][:-1]
    require(
        row["tokens"] == reference["tokens"]
        and row["finish"] == reference["finish"] == "length"
        and torch.cat(inputs).tolist() == expected
        and torch.cat(positions).tolist() == list(range(len(expected)))
        and [len(t) for t in outputs] == [len(prompt)] + [1] * (len(reference["tokens"]) - 1),
        "Unexpected target history",
    )
    return row, torch.cat(outputs).cpu()
