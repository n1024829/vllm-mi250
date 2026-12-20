"""CPU-only Mini experiment. Compress completed shared pages after a BF16 fill."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time

from cdna2.io import digest, read, save, sha
from cdna2.models import ROOT
from scripts.dspark_pair import require
from scripts.mi210.long_cache import NEEDLES
from scripts.mini_study import INPUTS


def pages(length, edge, page=64):
    """Keep both edges in BF16 and leave incomplete pages alone."""
    if min(length, edge) < 0 or page <= 0 or edge % page:
        raise ValueError("Invalid cache range")
    start = min(length, edge)
    return start, max(start, (length-edge)//page*page)


def fixture(data, tokenizer, length):
    require(digest(data) == INPUTS and length >= 512 and length % 256 == 0, "Wrong input or length")
    history = data["history"][:length]
    queries = {}
    for i, (label, code) in enumerate(NEEDLES.items()):
        # The first planted record in the original history starts at position 128.
        text = f"\nThe {label} code is {code}.\n"
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        start = (128, length//2, length-128)[i]
        history[start:start+len(ids)] = ids
        suffix = data["turns"][3 if i == 0 else i]
        require(len(suffix) == 32 and label in tokenizer.decode(suffix), "Wrong query")
        # Force the visible answer frame to measure the code itself, without free generation.
        queries[label] = (suffix + [200001, 200004], tokenizer.encode(code, add_special_tokens=False).ids)
    text = tokenizer.decode(history)
    require(all(text.count(code) == 1 for code in NEEDLES.values()), "Ambiguous planted code")
    return history, queries


def branch(source, visits, bounds, arm, restore):
    """The independent cache copy simulates view selection, not device storage cost."""
    cache = deepcopy(source)
    start, stop = bounds
    require(arm in ("bf16", "v8", "kv8", "late4"), "Unknown policy")
    if start == stop or arm == "bf16":
        return cache
    for idx in (visits[-4:] if arm == "late4" else visits):
        layer = cache.layers[idx]
        for bank in ([layer.values] if arm == "v8" else [layer.keys, layer.values]):
            region = bank[:, :, start:stop, :]
            require(region.shape == (1, 8, stop-start, 128), "Missing full-attention rows")
            region.copy_(restore(region, "int8"))
    return cache


def run(out, length):
    import torch
    sys.path.insert(0, str(ROOT / "runs/kv-cpu-pilot"))
    import pilot
    import visit_probe

    require(__debug__ and not out.exists(), "Use assertions and a fresh output")
    data = read(ROOT / "runs/mini-study-1217/inputs.private.json")
    edge = length // 8
    bounds = pages(length, edge)
    result = dict(cpu_only=True, complete=False, history=length, compressed_interval=bounds,
                  script=sha(__file__), rows={})
    started = time.monotonic()
    with torch.inference_mode(), visit_probe.target() as (model, tokenizer, _, _):
        history, queries = fixture(data, tokenizer, length)
        lm = model.model.language_model
        base = pilot.ProbeCache(lm.config, "bf16")

        def forward(ids, cache):
            cache.seen.clear()
            cache.writes.clear()
            output = lm(input_ids=torch.tensor([ids]), cache=cache, use_cache=True)
            require(output.cache is cache and cache.seen == pilot.SCHEDULE and cache.writes == pilot.FULL,
                    "Unexpected visit order")
            return output.last_hidden_state[0]

        for offset in range(0, length, 128):
            forward(history[offset:offset+128], base)
            print("BF16 prefix", offset+128, round(time.monotonic()-started, 1), flush=True)
        require(base.get_seq_length() == length, "Incomplete prefill")
        for label, (prompt, target) in queries.items():
            row = result["rows"][label] = {}
            for arm in ("bf16", "v8", "kv8", "late4"):
                cache = branch(base, pilot.FULL, bounds, arm, pilot.restore)
                hidden = forward(prompt + target[:-1], cache)[-len(target):]
                logits = model.logit_softcap(model.lm_head(hidden).float()).double().log_softmax(-1)
                require(logits.isfinite().all() and base.get_seq_length() == length, "Invalid cache or logits")
                if arm == "bf16":
                    ref = logits
                scores = pilot.compare(ref, logits, [prompt[-1]]+target)
                row[arm] = pilot.summary(scores)
                row[arm]["at_least_0.10"] = sum(abs(r["delta_nll"]) >= .10 for r in scores)
                save(out, result)
                print(label, arm, row[arm]["trial_correct"], row[arm]["max_abs_delta"], flush=True)
        result["complete"] = True
        save(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--length", type=int, default=512)
    args = cli.parse_args()
    run(args.output, args.length)
