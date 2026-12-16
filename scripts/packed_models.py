"""CPU-only shared projection checks against pinned tiny checkpoints."""
import argparse
from collections import Counter
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from safetensors import safe_open

from cdna2 import hf_reference, packed, packed_cpu, tiny_ergo, tiny_ergo_exact, tiny_ergo_replay, tiny_inkling
from cdna2.io import save, sha
from cdna2.small_weights import verify
from cdna2.tiny_ergo_checks import observe


def routing(ids, experts, first=0):
    return tuple(torch.tensor(x, dtype=torch.int32) for x in packed.align(ids.flatten().tolist(), first, experts))


def difference(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Nonfinite or inconsistent output")
    return dict(values=a.numel(), different=(a != b).sum().item(), max_abs=(a.float()-b.float()).abs().max().item())


def inkling(root):
    pin = verify(root, "tiny")
    counts = Counter()
    shards = 1
    local_calls = Counter()

    def shared(self, x, ids, name):
        w = self.tensors[name]
        scales = self.tensors[name+"_scale"]
        peaks = self.tensors.get(name+"_amax")
        denominator = self.tensors.get(name+"_outer_scale_denominator")
        repeat = ids.numel() // len(x)
        key = f"{'nvfp4' if self.nv else 'mxfp8'}_{name}"
        x = x.bfloat16().contiguous()
        if shards == 1:
            counts[key] += 1
            return packed.inkling_project(x, w, scales, peaks, denominator, routing(ids, len(w)), ids.numel(), repeat)

        # Assemble disjoint slots before the model's normal top-k reduction.
        # This isolates local expert mapping from collective rounding.
        if len(w) % shards or not ((ids >= 0) & (ids < len(w))).all():
            raise ValueError("Invalid virtual shard map")
        width = len(w) // shards
        result = x.new_zeros((ids.numel(), w.shape[1]))
        for start in range(0, len(w), width):
            local = slice(start, start + width)
            maxima = peaks[local] if self.nv else None
            partial = packed.inkling_project(x, w[local], scales[local], maxima, denominator,
                                             routing(ids, width, start), ids.numel(), repeat)
            remote = (ids < start) | (ids >= start + width)
            if partial[remote.flatten()].count_nonzero():
                raise ValueError("Nonlocal expert wrote a slot")
            result += partial
            local_calls[key] += 1
        return result

    with safe_open(str(root/"model.safetensors"), framework="pt", device="cpu") as weights:
        model, banks, source = hf_reference.load(torch, root, weights, "cpu", tiny_small=True)
        batch = torch.tensor([[149917, 151666, 150080, 260], [302, 149910, 149876, 158897]])
        control = model(input_ids=batch, use_cache=False).logits
        for bank in banks:
            bank.project = MethodType(shared, bank)
        actual = model(input_ids=batch, use_cache=False).logits
        checks = dict(pair=difference(actual, control),
                      reverse=difference(model(input_ids=batch.flip(0), use_cache=False).logits.flip(0), control),
                      solo=difference(model(input_ids=batch[:1], use_cache=False).logits, control[:1]))
        cached = tiny_inkling.cache_probe(torch, model)
        shards = 8
        checks["eight_shards"] = difference(model(input_ids=batch, use_cache=False).logits, control)
    exact = (all(x["different"] == 0 for x in checks.values()) and all(x["changed_logits"] == 0 for x in cached)
             and len(counts) == 4 and len(set(counts.values())) == 1 and min(counts.values()) > 0
             and local_calls.keys() == counts.keys() and sum(local_calls.values()) == shards * 2 * len(banks))
    return dict(model=pin["model"], revision=pin["revision"], source=source, calls=dict(counts), checks=checks,
                shard_calls=dict(local_calls), cached=cached, exact=exact)


def ergo(root, reference):
    raw = tiny_ergo.load(root)
    refs = tiny_ergo_replay.reference(reference)
    cases = {}
    for prefix in ("short", "window", "control"):
        for layer in ([1] if prefix == "control" else [1, 2, 3]):
            case = prefix if prefix == "control" else f"{prefix}.layer{layer}"
            def get(key):
                return refs[f"{case}.{key}"]
            ids = get("ids")
            route = routing(ids, 256)

            def project(x, name, repeat):
                key = f"layers.{layer}.feed_forward.{name}_proj"
                return packed.ergo_project(x.contiguous(), raw[key], raw[key + "_scale"], route, repeat)

            up = project(get("input"), "up", 8)
            act = up.relu().square()
            down = project(act, "down", 1)
            fixed = project(get("activation").reshape(-1, 128), "down", 1)
            cases[case] = {label: difference(obs.reshape_as(get(name)), get(name)) for label, obs, name in (
                ("up", up, "up"), ("activation", act, "activation"), ("down", down, "down"),
                ("down_fixed", fixed, "down"))}
    model = tiny_ergo.make_model(raw)
    layers = {}
    for i in (1, 2, 3):
        w = tiny_ergo_exact.submap(raw, f"layers.{i}.feed_forward.")
        for key in ("up", "down"):
            w[key] = w[key + "_proj"], w[key + "_proj_scale"]
        layers[i] = w

    def routed(x, bank, ids):
        values = x.reshape(-1, 128).contiguous()
        repeat = ids.numel() // len(values)
        return packed.ergo_project(values, *bank, routing(ids, len(bank[0])), repeat).reshape(*ids.shape, 128)

    # Use the existing corrected shared branch and RMS merge. Only the
    # routed multiplies are substituted, and only in this test process.
    forwards = {}
    for name, phase, tokens, keep in tiny_ergo_exact.sequences(refs):
        eager = observe(model, tokens, keep)
        with patch.object(tiny_ergo_exact, "routed", routed):
            logits, states = tiny_ergo_exact.corrected_forward(model, layers, tokens, keep)
        checks = {f"layer{i}.{key}": difference(eager[f"layer{i}.{key}"], state[key])
                  for i, state in states.items() for key in ("up", "activation", "down", "mlp")}
        checks["logits"] = difference(logits, eager["logits"])
        forwards[name] = dict(phase=phase, tokens=len(tokens), checks=checks)
    exact = all(s["different"] == 0 for c in cases.values() for s in c.values())
    exact &= all(s["different"] == 0 for c in forwards.values() for s in c["checks"].values())
    return dict(cases=cases, forwards=forwards, exact=exact)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inkling", type=Path, default=Path("staging/tiny-inkling-2-0a57c72"))
    parser.add_argument("--ergo", type=Path, default=Path("staging/tiny-ergo-66d2756"))
    parser.add_argument("--reference", type=Path, default=Path("runs/tiny-ergo/verified"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report path")
    torch.set_num_threads(4)
    sources = {Path(f).name: sha(f) for f in (__file__, packed.__file__, packed_cpu.__file__)}
    report = dict(torch=torch.__version__, device_execution=False, sources=sources, inkling=inkling(args.inkling),
                  ergo=ergo(args.ergo, args.reference))
    save(args.output, report)
    for model in ("inkling", "ergo"):
        print(model, "exact:", report[model]["exact"])
    if not (report["inkling"]["exact"] and report["ergo"]["exact"]):
        raise ValueError(f"Inspect numerical differences in {args.output}")


if __name__ == "__main__":
    main()
