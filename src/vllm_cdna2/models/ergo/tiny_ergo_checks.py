"""Build deterministic layer and KV-cache references from a local Tiny Ergo checkpoint."""

import argparse
import copy
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file

from vllm_cdna2.io import save, sha
from vllm_cdna2.models.ergo.tiny_ergo import LOCK, load, make_model, unpack
from vllm_cdna2.models.ergo.tiny_ergo_reference import decode_banks, feed_forward, forward, layer_weights, moe


def compare(name, expected, actual, atol=0.0):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(
            f"{name}: layout mismatch {expected.shape}/{expected.dtype} vs {actual.shape}/{actual.dtype}"
        )
    delta = (actual - expected).abs()
    if not torch.isfinite(delta).all() or delta.max() > atol:
        loc = (delta.isnan() | (delta > atol)).nonzero()[0].tolist()
        raise ValueError(f"{name}: first mismatch at {loc}, max abs {delta.max().item()}")
    if name.endswith("logits") and not torch.equal(expected.argmax(-1), actual.argmax(-1)):
        raise ValueError(f"{name}: different greedy token")
    return delta.max().item()


def observe(model, tokens, keep):
    """Collect the eager forward pass independently of the direct equations."""
    values = {}
    activations = {i: [] for i in range(1, 4)}
    with ExitStack() as stack:

        def watch(module, name, select=lambda args, out: out[0]):
            def hook(_, args, out):
                values[name] = select(args, out)

            stack.enter_context(module.register_forward_hook(hook))

        for i, layer in enumerate(model.model.layers):
            prefix = f"layer{i}."
            watch(layer.self_attn.o_proj, prefix + "attention")
            watch(layer, prefix + "output")
            watch(layer.mlp, prefix + "input", lambda args, out: args[0][0])
            watch(layer.mlp, prefix + "mlp")
            if i == 0:
                watch(layer.mlp.up_proj, prefix + "up")
                continue
            ff = layer.mlp

            # Eager dispatch visits occupied experts in ascending order. Recover
            # token/slot order below before comparing these intermediate rows.
            def collect(_, args, out, rows=activations[i]):
                rows.append((args[0], out))

            stack.enter_context(ff.experts.act_fn.register_forward_hook(collect))
            watch(ff.gate, prefix + "gate", lambda args, out: out)
            watch(ff.experts.post_expert_norm, prefix + "down", lambda args, out: args[0])
            watch(ff.experts.post_expert_norm, prefix + "norm", lambda args, out: out)
            watch(ff.experts, prefix + "routed", lambda args, out: out)
            watch(ff.shared_experts.up_proj, prefix + "shared_up")
            watch(ff.shared_experts.down_proj, prefix + "shared_down")
            watch(ff.shared_experts, prefix + "shared")
        watch(model.model.norm, "final")
        values["logits"] = model(input_ids=tokens[None], use_cache=False, logits_to_keep=keep).logits[0]

    for i in range(1, 4):
        prefix = f"layer{i}."
        router, weights, ids = values.pop(prefix + "gate")
        values[prefix + "router"] = router
        values[prefix + "ids"], order = ids.sort(1)
        values[prefix + "gamma"] = weights.gather(1, order)
        restore = ids.flatten().argsort(stable=True).argsort()
        for name, rows in zip(("up", "activation"), zip(*activations[i]), strict=True):
            values[prefix + name] = torch.cat(rows)[restore]
        for key in ("up", "activation", "down", "norm"):
            rows = values[prefix + key].reshape(len(tokens), 8, 128)
            values[prefix + key] = rows.gather(1, order[..., None].expand_as(rows))
    return values


def check_cache(model, tokens, reference):
    """Prefill through position 509, then decode one token at a time across eviction."""
    cache = None
    records = []
    for length in range(510, 515):
        chunk = tokens[:length] if cache is None else tokens[length - 1 : length]
        step = model(input_ids=chunk[None], cache=cache, use_cache=True, logits_to_keep=1)
        cache = step.cache
        sizes = [layer.keys.shape[-2] for layer in cache.layers]
        if (
            sizes != [min(length, 511)] * 3 + [length]
            or cache.get_seq_length() != length
            or any(layer.values.shape != layer.keys.shape for layer in cache.layers)
        ):
            raise ValueError(f"Incorrect KV retention at {length}: {sizes}")
        delta = compare(f"cache.{length}.logits", reference[length - 510], step.logits[0, -1], 2e-6)
        records.append(dict(length=length, stored=sizes, max_abs=delta, argmax=step.logits.argmax().item()))
    return records


def check_batch(model, sequences):
    """Two unequal left-padded prompts, a greedy step, then compare both against fresh runs."""
    lengths = torch.tensor([len(s) for s in sequences])
    cols = torch.arange(lengths.max())
    mask = (cols[None] >= lengths.max() - lengths[:, None]).long()
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    ids = torch.zeros_like(mask)
    ids[mask.bool()] = torch.cat(sequences)
    pre = model(input_ids=ids, position_ids=positions, attention_mask=mask, use_cache=True, logits_to_keep=1)
    next_ids = pre.logits.argmax(-1)
    step = model(
        input_ids=next_ids,
        cache=pre.cache,
        position_ids=lengths[:, None],
        use_cache=True,
        attention_mask=torch.cat((mask, torch.ones_like(next_ids)), dim=1),
        logits_to_keep=1,
    )
    rows = []
    for i, seq in enumerate(sequences):
        single = model(input_ids=torch.cat((seq, next_ids[i]))[None], use_cache=False, logits_to_keep=2)
        batch = torch.cat((pre.logits[i], step.logits[i]))
        delta = compare(f"batch.{i}.logits", single.logits[0], batch, 2e-6)
        rows.append(dict(length=len(seq), greedy=batch.argmax(-1).tolist(), max_abs=delta))
    return rows


def control(model, raw, banks, short):
    """Do not let neutral learned parameters hide a skipped bias or a wrong scale index."""
    weights = feed_forward(layer_weights(raw, banks, 1))
    ids = torch.arange(256)
    channel = torch.arange(128)
    weights["router_bias"] = torch.linspace(-0.4, 0.4, 256)
    weights["expert_output_norm.scale"] = 0.5 + ((ids[:, None] + channel) % 13) / 16
    weights["shared_expert_output_norm.scale"] = 0.75 + (channel % 5) / 8
    x = short["layer1.input"]
    expected = moe(x, weights)
    if torch.equal(short["layer1.ids"], expected["ids"]):
        raise ValueError("Control did not change routing")

    mlp = copy.deepcopy(model.model.layers[1].mlp)
    mlp.gate.e_score_correction_bias.copy_(weights["router_bias"])
    mlp.experts.post_expert_norm.weight.copy_(weights["expert_output_norm.scale"])
    mlp.shared_experts.norm.weight.copy_(weights["shared_expert_output_norm.scale"])
    _, gamma, chosen = mlp.gate(x)
    selected, order = chosen.sort(1)
    compare("control.ids", expected["ids"], selected)
    compare("control.gamma", expected["gamma"], gamma.gather(1, order))
    compare("control.routed", expected["routed"], mlp.experts(x, chosen, gamma))
    compare("control.shared", expected["shared"], mlp.shared_experts(x))
    compare("control.mlp", expected["mlp"], mlp(x))
    for key in ("router_bias", "expert_output_norm.scale", "shared_expert_output_norm.scale"):
        expected[key] = weights[key]
    return expected


def official_samples(directory):
    from vllm_cdna2.sample_checks import prefixes

    checked = {}
    for row in prefixes(directory, 2290984, include_data=True):
        if row["model"] != "Amazon-FMR/Ergo":
            continue
        n = row["rows"]
        packed, scale = [
            torch.frombuffer(bytearray(row[k]), dtype=torch.uint8).reshape(n, -1)
            for k in ("packed", "scales")
        ]
        actual = unpack(packed, scale)
        compare(row["tensor"], torch.tensor(row["weights"]), actual.float())
        checked[row["tensor"]] = list(actual.shape)
    if sorted(checked.values()) != [[16, 8192], [32, 4096]]:
        raise ValueError("Incomplete official Ergo sample coverage")
    return checked


@torch.inference_mode()
def run(root, output, samples=None):
    import transformers
    from tokenizers import Tokenizer

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    raw = load(root)
    output.mkdir(parents=True, exist_ok=False)
    model = make_model(raw)
    decoded = decode_banks(raw, model)
    print("Verified every routed expert against the scalar decoder", flush=True)
    sources = ("tiny_ergo.py", "tiny_ergo_reference.py", "tiny_ergo_checks.py", "reference.py")
    report = dict(
        checkpoint=LOCK,
        device="cpu",
        device_execution_gfx90a=False,
        source_sha256={f: sha(Path(__file__).with_name(f)) for f in sources},
        torch=torch.__version__,
        transformers=transformers.__version__,
        threads=torch.get_num_threads(),
        decoded_values=sum(v.numel() for v in decoded.values()),
        official_samples=official_samples(samples) if samples else None,
        cases={},
    )
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompt = "Four short sequences use the same key and value cache. Which token comes next?"
    short = torch.tensor([2] + tokenizer.encode(prompt, add_special_tokens=False).ids[:15])
    tensors = {}
    for case, tokens, keep in (("short", short, 1), ("window", torch.arange(2, 516), 5)):
        expected = forward(tokens, raw, decoded, keep)
        observed = observe(model, tokens, keep)
        if set(observed) != {k for k in expected if not k.endswith(".reduction_order")}:
            raise ValueError("Incomplete layer observations")
        errors = {
            k: compare(case + "." + k, expected[k], v, 2e-6 if v.dtype == torch.float32 else 0.0)
            for k, v in observed.items()
        }
        report["cases"][case] = dict(
            tokens=len(tokens),
            max_abs=errors,
            greedy=expected["logits"].argmax(-1).tolist(),
            expert_coverage=[expected[f"layer{i}.ids"].unique().numel() for i in range(1, 4)],
        )
        print(case, "largest stage error", max(errors.values()), flush=True)
        tensors[case + ".tokens"] = tokens
        tensors.update({case + "." + k: v for k, v in expected.items()})
        if case == "short":
            varied = control(model, raw, decoded, expected)
            tensors.update({"control." + k: v for k, v in varied.items()})
            report["control"] = "bias, weights, routed, shared and combined passed"
            report["batch"] = check_batch(model, [short[:7], short])
        else:
            report["cache"] = check_cache(model, tokens, expected["logits"])

    data = output / "reference.safetensors"
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(data))
    report.update(reference_sha256=sha(data), tensors=len(tensors), verdict="passed")
    save(output / "manifest.json", report)
    print("CPU checks passed", report["reference_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--samples", type=Path, help="Separate locked official sample pack")
    args = cli.parse_args()
    run(args.checkpoint, args.output, args.samples)
