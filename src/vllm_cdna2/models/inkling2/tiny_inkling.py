"""CPU diagnostic for the pinned random, non-looped Inkling 2 test model."""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

from vllm_cdna2 import hf_reference
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.inkling2_small.small_weights import verify
from vllm_cdna2.runtime import backend_source


def check_loader(torch, banks):
    """Exercise the verified plugin loader against real packed tensors on CPU."""
    source = backend_source("moe.py")
    (node,) = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == "_load_expert_shard"
    ]
    env = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "moe.py", "exec"), env)
    counts = {}
    for tp in (1, 2, 4):
        copies = 0
        for bank in banks:
            for name, weight in bank.tensors.items():
                if name.endswith("_outer_scale_denominator"):
                    continue
                if weight.shape[0] != 96:
                    raise ValueError("Expected 96 tiny experts")
                parts = []
                for rank in range(tp):
                    dest = torch.empty_like(weight[: 96 // tp])
                    local = SimpleNamespace(num_experts=96 // tp, ep_rank=rank)
                    env["_load_expert_shard"](local, dest, weight)
                    parts.append(dest)
                    copies += 1
                if not torch.equal(torch.cat(parts).view(torch.uint8), weight.view(torch.uint8)):
                    raise ValueError(f"Incorrect TP{tp} reconstruction of {name}")
        counts[str(tp)] = copies
    return counts


def cache_probe(torch, model):
    """Compare cached decoding and batch order against eight uncached controls."""
    ids = torch.randint(100, 149000, (8, 11), generator=torch.Generator().manual_seed(3062))
    ids[:, :2] = torch.tensor([149917, 151666])
    controls = torch.cat(
        [model(input_ids=row[None], use_cache=False, logits_to_keep=2).logits for row in ids]
    )
    checks = []
    for users in (4, 6, 8):
        order = torch.arange(users - 1, -1, -1)
        batch = ids[order]
        output = model(input_ids=batch[:, :9], use_cache=True, logits_to_keep=1)
        suffix = []
        for pos in (9, 10):
            if output.cache is None or output.cache.get_seq_length() != pos:
                raise ValueError("Missing or stale decode cache")
            output = model(input_ids=batch[:, pos : pos + 1], cache=output.cache, use_cache=True)
            suffix.append(output.logits)
        actual = torch.cat(suffix, dim=1)
        reference = controls[order]
        if actual.shape != reference.shape or not torch.isfinite(actual).all():
            raise ValueError("Invalid cached logits")
        diff = (actual - reference).abs()
        checks.append(
            dict(
                users=users,
                positions=2,
                max_abs=diff.max().item(),
                changed_logits=diff.count_nonzero().item(),
                changed_winners=(actual.argmax(-1) != reference.argmax(-1)).sum().item(),
            )
        )
    return checks


def run(root):
    import torch
    import transformers
    from safetensors import safe_open

    from vllm_cdna2.models.inkling2_mini.dflash_cpu import CPUProjection

    pin = verify(root, "tiny")
    torch.set_num_threads(4)
    hf_reference.check_rounding(torch, "cpu")
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as weights:
        model, banks, source = hf_reference.load(
            torch, root, weights, "cpu", cpu_projection=CPUProjection(), tiny_small=True
        )
        copies = check_loader(torch, banks)

        @torch.inference_mode()
        def logits(batch):
            for bank in banks:
                bank.visits = 0
            values = model(input_ids=torch.tensor(batch), use_cache=False).logits.float()
            if (
                values.shape != (len(batch), len(batch[0]), 200058)
                or not torch.isfinite(values).all()
                or any(b.visits != 1 for b in banks)
            ):
                raise ValueError("Unexpected output shape, nonfinite logits or missed layer")
            return values

        a, b = [149917, 151666, 150080, 260], [302, 149910, 149876, 158897]
        singles = torch.cat([logits([a]), logits([b])])
        mixed = logits([a, b])
        reversed_order = logits([b, a]).flip(0)
        repeated = logits([a, a])
        errors = {}
        for label, ref, values in (
            ("solo_vs_pair", singles, mixed),
            ("permutation", mixed, reversed_order),
            ("duplicates", repeated[:1], repeated[1:]),
        ):
            diff = (ref - values).abs()
            errors[label] = dict(
                max_abs=diff.max().item(),
                changed_logits=diff.count_nonzero().item(),
                changed_winners=(ref.argmax(-1) != values.argmax(-1)).sum().item(),
            )
        # Compare the fast CPU lookup with the independent explicit unpack path.
        direct = hf_reference.load(torch, root, weights, "cpu", tiny_small=True)[0]
        with torch.inference_mode():
            control = direct(input_ids=torch.tensor([a, b]), use_cache=False).logits.float()
        if not torch.equal(control, mixed):
            raise ValueError(f"CPU expert decoders disagree: {(control - mixed).abs().max().item()}")
        with torch.inference_mode():
            cached = cache_probe(torch, model)
    return dict(
        checkpoint=pin,
        torch=torch.__version__,
        transformers=transformers.__version__,
        source_sha256=source,
        loader_copies=copies,
        layers_per_forward=len(banks),
        input_sha256=digest([a, b]),
        winners=singles.argmax(-1).tolist(),
        comparison=errors,
        cached_vs_solo=cached,
        packed_decoder_agreement=True,
        device_execution=False,
        qualified=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a fresh report path")
    result = run(args.checkpoint)
    save(args.report, result)
    print(result)
