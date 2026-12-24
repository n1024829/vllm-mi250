"""Offline Nano MTP depth experiments. No runtime or graph dispatch."""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_spec as spec
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_nano import mtp_replay, reference_4k
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, compare, require

HIDDEN = "06813e5e791d037f364e680bc87d0c905b0ff9eca4ad21f64d2ec46285c6e980"
DEPTH_ONE = {"english": (38, 24), "french": (42, 20), "code": (37, 26), "maths": (34, 29), "json": (36, 26)}


def sampled_round(depth, proposal, target, generator, *, cancelled):
    """Run pure probability callbacks with a private CPU RNG. Commit only on success.

    proposal(prefix) supplies the conditional distribution at the next draft step.
    target(proposals) returns conditional rows plus a bonus distribution. A sampled
    rejection consumes the draft draws through the rejected token and no later draws.
    """
    require(type(depth) is int and 1 <= depth <= 3, "Invalid Nano draft depth")
    # Independent substreams make verifier draws insensitive to a discarded draft suffix.
    draft_rng, verify_rng = generator
    require(
        draft_rng.device.type == verify_rng.device.type == "cpu"
        and draft_rng.initial_seed() != verify_rng.initial_seed(),
        "Use separate CPU generators with different seeds",
    )
    q = torch.Generator().set_state(draft_rng.get_state())
    p = torch.Generator().set_state(verify_rng.get_state())
    ids, rows, checkpoints = [], [], []
    for _ in range(depth):
        if cancelled():
            return None
        row = proposal(tuple(ids)).double().clone()
        require(row.ndim == 1 and row.device.type == "cpu", "Expected one CPU distribution")
        rows.append(row)
        ids.append(int(torch.multinomial(row, 1, generator=q)))
        checkpoints.append(q.get_state())
    if cancelled():
        return None
    decision = spec.sample_verify(ids, target(tuple(ids)), torch.stack(rows), p)
    if cancelled():
        return None
    draft_rng.set_state(checkpoints[min(decision.accepted, depth - 1)])
    verify_rng.set_state(p.get_state())
    return decision


def opportunities(tokens, hidden, start, weights, cfg):
    """Longest accepted prefix at each possible round start, including skipped positions."""
    require(
        len(hidden) + 1 == len(tokens)
        and hidden.shape == (len(hidden), cfg["dim"])
        and 1 <= start < len(hidden) <= cfg["mtp"]["dsa"]["topk"]
        and all(type(t) is int and 0 <= t < cfg["vocab_size"] for t in tokens),
        "Invalid Nano opportunity history",
    )
    teacher = None
    hits = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for pos in range(1, len(hidden) - 1):
            token, h = tokens[pos], hidden[pos - 1 : pos]
            if pos < start:
                teacher = draft.prepare(token, h, teacher, weights, cfg)[0]
                continue
            width = min(3, len(hidden) - pos - 1)
            state = token, h, teacher
            proposed = []
            for _ in range(width):
                _, state = draft.optimized_step(state, weights, cfg, pool)
                proposed.append(state[0])
                if len(proposed) == 1:
                    # Only the first KV row used the target hidden state. Keep it even
                    # on a miss. Later positions must replay with teacher states.
                    teacher = state[2]
                # The first mismatch censors the remaining conditional hits.
                # Avoid scoring draft-only suffixes that no policy can accept.
                if state[0] != tokens[pos + len(proposed)]:
                    break
            require(len(teacher) == pos, "Bad teacher cache length")
            decision = spec.verify(proposed, tokens[pos + 1 : pos + len(proposed) + 2])
            hits.append(decision.accepted)
    return hits


def simulate(histories, costs, depth=None):
    """Replay a FIFO batch with continuous refill and shrinking verification windows.

    costs[n][k] is the all-in time for a padded n-request batch at depth k,
    including drafting, verification and recovery. The shared target seed is excluded.
    """
    require(
        histories
        and all(
            h and all(type(a) is int and 0 <= a <= min(3, len(h) - j) for j, a in enumerate(h))
            for h in histories
        ),
        "Invalid acceptance history",
    )
    require(
        costs
        and all(type(k) is int for k in costs)
        and set(costs) == set(range(1, len(costs) + 1))
        and all(
            len(row) == 4 and all(type(c) in (int, float) and math.isfinite(c) and c > 0 for c in row)
            for row in costs.values()
        )
        and (depth is None or type(depth) is int and 0 <= depth <= 3),
        "Invalid Nano batch costs or depth",
    )
    pending = iter(histories)
    live = []
    seen = [0] * 3
    matched = [0] * 3
    tokens = rounds = proposed = accepted = 0
    elapsed = 0.0
    widths = [0] * 4
    while True:
        while len(live) < len(costs) and (history := next(pending, None)) is not None:
            live.append((history, 0))
        if not live:
            break
        row = costs[len(live)]
        limits = [min(3, len(h) - i) for h, i in live]
        if depth is None:
            # Start from a uniform Beta(1,1) prior for each conditional acceptance.
            # Update only for reached positions. Do not learn from skipped windows.
            expected = [1.0]
            survival = 1.0
            for j in range(3):
                survival *= (matched[j] + 1) / (seen[j] + 2)
                expected.append(expected[-1] + survival)
            k = max(
                range(max(limits) + 1),
                key=lambda d: sum(expected[min(d, limit)] for limit in limits) / row[d],
            )
        else:
            k = min(depth, max(limits))
        elapsed += row[k]
        require(math.isfinite(elapsed), "Nonfinite total batch time")
        widths[k] += 1
        rounds += 1
        carry = []
        for (history, i), limit in zip(live, limits, strict=True):
            width = min(k, limit)
            hits = min(width, history[i]) if width else 0
            for j in range(min(width, hits + 1)):
                seen[j] += 1
                matched[j] += j < hits
            proposed += width
            accepted += hits
            tokens += hits + 1
            i += hits + 1
            if i <= len(history):
                carry.append((history, i))
        live = carry
    require(tokens == sum(len(h) + 1 for h in histories), "Missing target continuation")
    require(math.isfinite(tokens / elapsed), "Nonfinite throughput")
    return dict(
        tokens=tokens,
        rounds=rounds,
        widths=widths,
        proposed=proposed,
        accepted=accepted,
        reached=seen,
        matched=matched,
        elapsed=elapsed,
        tokens_per_unit=tokens / elapsed,
    )


@torch.inference_mode()
def run(root, kit, source, costs=None):
    revision, cases = mtp_replay.locked(kit)
    path = source / "hidden.safetensors"
    require(sha(path) == HIDDEN, "Changed Nano hidden history")
    hidden = load_file(str(path), device="cpu")
    require(set(hidden) == set(CASES), "Missing target history")
    cfg, raw, manifest = store.load(root, "nano")
    require(manifest["revision"] == revision, "Wrong Nano draft")
    weights = fast.prepare(raw)
    matrix = weights["output.weight"]
    require(matrix.shape == (262144, 3072), "Incomplete vocabulary")
    observed = {
        k: mtp_replay.score_rows(hidden[k], len(p), len(cases[k]["tokens"]), matrix)
        for k, (_, p) in CASES.items()
    }
    errors = compare(observed, cases, cap=reference_4k.DECISIONS)
    histories = []
    for name, (_, prompt) in CASES.items():
        tokens = prompt + cases[name]["tokens"]
        histories.append(opportunities(tokens, hidden[name], len(prompt), weights, cfg))
        control = simulate([histories[-1]], {1: [1] * 4}, 1)
        require((control["proposed"], control["accepted"]) == DEPTH_ONE[name], "Depth-one regression")
    result = dict(
        cpu_only=True,
        device_execution=False,
        source=sha(__file__),
        draft=digest(manifest),
        history=HIDDEN,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        errors=errors,
        serial=[simulate(histories, {1: [1] * 4}, k) for k in range(4)],
    )
    if costs is not None:
        table = read(costs)
        require(set(table) == {str(k) for k in range(1, len(table) + 1)}, "Missing batch size")
        data = {int(k): row for k, row in table.items()}
        result.update(
            assumed_costs=table,
            fixed=[simulate(histories, data, k) for k in range(4)],
            adaptive=simulate(histories, data),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "kit", "source", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--costs", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh private report")
    torch.set_num_threads(2)
    save(args.output, run(args.root, args.kit, args.source, args.costs))
