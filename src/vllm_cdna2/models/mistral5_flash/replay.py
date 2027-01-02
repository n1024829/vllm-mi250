"""Offline Flash MTP checks against the independently verified M3.1 CPU history."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_spec as spec
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint

MANIFEST = "10c938d36dd6e880bd044d0977bebf0a713079259327ec25874934f987cd9a67"
HISTORY = "179d3f14c235a1ad00c46626e978b3896fa31ba71f6c89c90495b169f38b9829"


def load_history(folder):
    report = folder / "manifest.json"
    tensor = folder / "history.safetensors"
    if sha(report) != MANIFEST or sha(tensor) != HISTORY:
        raise ValueError("Changed M3.1 history")
    trace = read(report)
    data = load_file(str(tensor), device="cpu")
    if set(data) != {"hidden"} or trace["hidden_sha256"] != HISTORY:
        raise ValueError("Unbound Flash hidden rows")
    return trace, data["hidden"]


def validate(trace, hidden, cfg, weights, manifest, lock):
    """Bind each target prediction to a causal draft input in the shared Tekken vocabulary."""
    tokens, seed, rows = trace["tokens"], trace["prompt_ids"], trace["rows"]
    start = len(seed)
    size, dim = cfg["vocab_size"], cfg["dim"]
    mtp = cfg["mtp"]
    if (
        type(trace["schema"]) is not int
        or trace["schema"] not in (1, 2)
        or trace["acceptance_measured"] is not False
        or trace["draft"] != digest(manifest)
        or trace["target_lock"] != digest(lock)
        or trace["tokenizer"] != store.TEKKEN
        or (trace["model"], trace["revision"]) != (manifest["model"], manifest["revision"])
        or mtp["target_activation_layers"] != "-1"
        or mtp["dsa"]["fp8_kv_cache"]
        or mtp.get("shortcut_moe")
        or not seed
        or seed[0] != 1
        or tokens[:start] != seed
        or not 3 <= len(tokens) - start <= trace["count"] <= 64
        or 2 in tokens[start:-1]
        or (len(tokens) - start < trace["count"] and tokens[-1] != 2)
        or any(type(t) is not int or not 0 <= t < size for t in tokens)
        or len(rows) != len(tokens) - 1
        or len(rows) > min(64, mtp["dsa"]["topk"], cfg["dsa"]["topk"])
        or hidden.shape != (len(rows), dim)
        or hidden.dtype != torch.bfloat16
        or any(
            weights[key].shape != (size, dim) or weights[key].dtype != torch.bfloat16 for key in store.VOCAB
        )
    ):
        raise ValueError("Inconsistent Flash target and draft")
    for i, row in enumerate(rows):
        h = hidden[i : i + 1]
        if (row["position"], row["input_id"], row["hidden"]) != (i, tokens[i], fingerprint(h)):
            raise ValueError("Misaligned Flash input")
        if i + 1 < start:
            if "next_position" in row or "token" in row:
                raise ValueError("Unexpected prompt decision")
            continue
        logits = vocab.logits(h, weights["output.weight"])[0]
        token = int(logits.argmax())
        score = float((logits.double() if trace["schema"] == 2 else logits).log_softmax(0)[token])
        if (
            row["next_position"] != i + 1
            or row["token"] != token
            or token != tokens[i + 1]
            or not 0 <= row["max_error"] <= 1e-4
            or abs(row["logprob"] - row["reference"]) > row["max_error"]
            or not all(abs(score - row[key]) <= 1e-4 for key in ("logprob", "reference"))
        ):
            raise ValueError("Flash vocabulary or position mismatch")


def audit(tokens, hidden, start, cfg, weights, depth):
    """Cross-check prepared contiguous proposals against eager, mutable sparse execution."""
    result = spec.replay(tokens, hidden, start, fast.prepare(weights), cfg, depth=depth)
    cache = SparseHistory(len(hidden), cfg["mtp"]["dsa"])
    clean = SparseHistory(len(hidden), cfg["mtp"]["dsa"])
    position = start

    def commit(end):
        # Pair target output h[i] with the next input token, including the correction or bonus.
        for i in range(len(clean), end):
            draft.prepare(tokens[i + 1], hidden[i : i + 1], clean, weights, cfg)
            if i >= len(cache):
                draft.prepare(tokens[i + 1], hidden[i : i + 1], cache, weights, cfg)
        if len(cache) != end or any(
            not torch.equal(a[:end], b[:end]) for a, b in ((cache.kv, clean.kv), (cache.index, clean.index))
        ):
            raise ValueError("Stale Flash draft state")

    commit(position - 1)
    rounds = []
    for event in result["events"]:
        width = min(depth, len(hidden) - position - 1)
        if width <= 0 or event["position"] != position or len(cache) != position - 1:
            raise ValueError("Misaligned Flash verification")
        token, h = tokens[position], hidden[position - 1 : position]
        proposals = []
        for _ in range(width):
            step = draft.prepare(token, h, cache, weights, cfg)
            token, h, _ = draft.finish(step, weights, cfg)
            proposals.append(token)
        target = tokens[position + 1 : position + width + 2]
        accepted = next((j for j, t in enumerate(proposals) if t != target[j]), width)
        if (
            proposals != event["proposed"]
            or event["target"] != target
            or event["accepted"] != accepted
            or event["bonus"] != (accepted == width)
            or list(event["emitted"]) != target[: accepted + 1]
        ):
            raise ValueError("Flash proposal or acceptance mismatch")
        rounds.append((width, accepted))
        # The first proposal used a real teacher pair, even on immediate rejection.
        # All later rows are provisional, including rows after a matched token.
        cache.rollback(position)
        position += accepted + 1
        commit(position - 1)
    if (
        not rounds
        or not 0 <= len(hidden) - position <= 1
        or result["emitted"] != tokens[start:]
        or result["summary"] != spec.summarize(rounds)
    ):
        raise ValueError("Incomplete Flash reconstruction")
    commit(len(hidden))
    return dict(
        rounds=rounds,
        summary=result["summary"],
        # Later speculative slots stop being eligible after the first rejection.
        eligible=[sum(i < width and i <= accepted for width, accepted in rounds) for i in range(depth)],
        target_only_tail=len(hidden) - position,
        committed=len(cache),
    )


@torch.inference_mode()
def run(root, folder, *, verify=None, prompt="1", count=3):
    if verify is None:
        if prompt != "1" or count != 3:
            raise ValueError("Non-default replay requires an offline manifest check")
        trace, hidden = load_history(folder)
    else:
        # A newly staged Linux trace must reproduce all target layers offline.
        # Its runtime and manifest need not match the original Windows run.
        from vllm_cdna2.models.mistral5_flash import history

        trace, hidden = history.run(root, folder, prompt=prompt, count=count, expected=verify)
    cfg, weights, manifest = store.load(root, "flash")
    _, lock = fixtures.fixture("flash", draft=True)
    validate(trace, hidden, cfg, weights, manifest, lock)
    start = len(trace["prompt_ids"])
    depth = min(cfg["mtp"]["depth"], len(hidden) - start - 1)
    return dict(
        cpu_only=True,
        serving=False,
        manifest=sha(folder / "manifest.json"),
        history=trace["hidden_sha256"],
        draft=digest(manifest),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        replay={str(d): audit(trace["tokens"], hidden, start, cfg, weights, d) for d in range(1, depth + 1)},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("history", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--verify", help="Recompute a local history offline against this manifest SHA256")
    cli.add_argument("--prompt", default="1")
    cli.add_argument("--count", type=int, default=3)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh private report")
    save(args.output, run(args.root, args.history, verify=args.verify, prompt=args.prompt, count=args.count))
