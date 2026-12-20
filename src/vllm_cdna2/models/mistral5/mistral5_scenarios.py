"""Full-draft CPU recovery tests with forced target decisions and synthetic states."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_spec as spec
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory
from vllm_cdna2.models.mistral5.mistral5_probe import compare, fingerprint

PROMPTS = {
    "english": "The capital of France is",
    "coding": "def add(a, b):\n    return",
    "math": "125 + 17 =",
    "french": "Bonjour à tous !",
    "json": '{"answer":',
}


def exercise(tokens, hidden, cfg, w, pool):
    cache = SparseHistory(len(tokens) + 5, cfg["mtp"]["dsa"])
    baseline = None
    for i, token in enumerate(tokens[:-1]):
        baseline = draft.prepare(token, hidden[i : i + 1], baseline, w, cfg)[0]
        draft.prepare(token, hidden[i : i + 1], cache, w, cfg)
    base = len(cache)
    if base:
        compare(cache.kv[:base], baseline)
    state = tokens[-1], hidden[base : base + 1], cache
    proposed, margins, candidates = [], [], []

    def head(h, weight):
        scores = vocab.logits(h, weight)[0]
        values, ids = vocab.distributed_topk(scores, 2, 8)
        candidates.append(int(ids[1]))
        margins.append(float(values[0] - values[1]))
        return int(ids[0])

    for _ in range(3):
        _, state = draft.optimized_step(state, w, cfg, pool, head=head)
        proposed.append(state[0])
    tests = 0
    # Force a first disagreement at each possible slot. Later matches must
    # not contribute to acceptance. Restore the original committed context
    # and rebuild from teacher states, checking all KV bytes at every step.
    for width in (1, 2, 3):
        for n in range(width + 1):
            target = proposed[:width] + [tokens[-1]]
            if n < width:
                target[n] = candidates[n]
            result = spec.verify(proposed[:width], target)
            if (
                result.accepted != n
                or result.bonus != (n == width)
                or result.emitted != tuple(target[: n + 1])
            ):
                raise ValueError("Incorrect prefix, bonus or correction")
            cache.rollback(base)
            control = baseline
            for j, token in enumerate([tokens[-1], *result.emitted]):
                teacher = hidden[base + j : base + j + 1]
                draft.prepare(token, teacher, cache, w, cfg)
                control = draft.prepare(token, teacher, control, w, cfg)[0]
                compare(cache.kv[: len(cache)], control)
            tests += 1
    return dict(
        prompt_ids=tokens,
        proposals=proposed,
        margins=margins,
        forced_cases=tests,
        last_cache=fingerprint(cache.kv[: len(cache)]),
    )


def run(name):
    root = Path("staging/mistral5") / name
    cfg, raw, manifest = store.load(root, name)
    enc = vocab.tokenizer(root.parent / "tekken.json")
    w = fast.prepare(raw)
    gen = torch.Generator().manual_seed(512)
    results = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for label, prompt in PROMPTS.items():
            tokens = enc.encode_ordinary(prompt)
            hidden = torch.randn(len(tokens) + 4, cfg["dim"], generator=gen).to(cpu.BF)
            results[label] = exercise(tokens, hidden, cfg, w, pool)
            print(name, label, results[label]["forced_cases"], flush=True)
    return dict(
        model=name,
        revision=manifest["revision"],
        cases=results,
        acceptance_measured=False,
        synthetic_target=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("nano", "flash"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if not __debug__ or args.output.exists():
        cli.error("Use assertions and a fresh output")
    torch.set_num_threads(2)
    with torch.inference_mode():
        save(args.output, run(args.name))
