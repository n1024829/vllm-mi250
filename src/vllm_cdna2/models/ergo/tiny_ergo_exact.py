"""Test explicit Tiny Ergo reductions against unmodified CPU eager observations and the saved replay."""

import argparse
from pathlib import Path

import numpy as np
import torch

from vllm_cdna2.io import digest, save, sha
from vllm_cdna2.models.ergo.ergo_parity import predict, serial_sum, wave_sum
from vllm_cdna2.models.ergo.tiny_ergo import BF, load, make_model, unpack
from vllm_cdna2.models.ergo.tiny_ergo_checks import compare, observe
from vllm_cdna2.models.ergo.tiny_ergo_replay import reference

SEED = 934771
HOLDOUTS = (1, 17, 257, 513)
KEYS = (
    "input",
    "router",
    "ids",
    "gamma",
    "up",
    "activation",
    "down",
    "norm",
    "routed",
    "shared_up",
    "shared_down",
    "shared",
    "mlp",
)


def serial(x, axis):
    """Do not let a framework reduction choose a different tree."""
    terms = iter(x.unbind(axis))
    total = next(terms)
    for term in terms:
        total = total + term
    return total


def shared_sum(products):
    """AVX2 output-major BF16 linear on the reference host."""
    for n in (64, 32, 16, 8):
        products = products[..., :n] + products[..., n:]
    return serial(products, -1)


def routed_sum(products):
    """Four interleaved accumulators for the input-major routed weights."""
    return serial(serial(products.unflatten(-1, (32, 4)), -2), -1)


def rms_sum(products):
    """Contiguous 128-term FP32 mean before its final division."""
    blocks = products.unflatten(-1, (4, 4, 8))
    return serial(serial(serial(blocks, -3), -2), -1)


def normalize(x, scale):
    v = x.float()
    mean = rms_sum(v.square()) / 128
    # Separate correctly rounded sqrt and reciprocal for this CPU.
    inv = (mean + 1e-12).double().sqrt().float().reciprocal()
    return (v * inv[..., None] * scale).bfloat16()


def dense(x, weight):
    return shared_sum(x.float()[:, None] * weight.T.float()).bfloat16()


def routed(x, weight, ids):
    chunks = []
    for rows, experts in zip(x.split(16), ids.split(16), strict=True):
        products = rows.float().unsqueeze(-2) * weight[experts].float()
        chunks.append(routed_sum(products).bfloat16())
    return torch.cat(chunks)


def expert_forward(x, w):
    """Only actual hidden states and release weights enter this path. No reference intermediates."""
    if x.ndim != 2 or x.shape[1] != 128 or x.dtype != BF or x.device.type != "cpu":
        raise ValueError("Expected Tiny Ergo CPU BF16 hidden states")
    router = x.float() @ w["gate_kernel"].float()
    scores = router.sigmoid()
    selected = (scores + w["router_bias"]).topk(8, sorted=False).indices
    gain = scores.gather(1, selected)
    gain = (gain / (gain.sum(1, keepdim=True) + 1e-20) * 8**0.5).bfloat16().float()
    ids, sort = selected.sort(1)
    order, gamma = sort.argsort(1), gain.gather(1, sort)
    up = routed(x[:, None], w["up"], ids)
    activation = up.relu().square()
    down = routed(activation, w["down"], ids)
    norm = normalize(down, w["expert_output_norm.scale"][ids])
    total = serial_sum(norm, gamma, order)
    shared_up = dense(x, w["shared_up_proj"])
    shared_down = dense(shared_up.relu().square(), w["shared_down_proj"])
    shared = normalize(shared_down, w["shared_expert_output_norm.scale"])
    return dict(
        input=x,
        router=router,
        ids=ids,
        gamma=gamma,
        reduction_order=order,
        up=up,
        activation=activation,
        down=down,
        norm=norm,
        routed=total,
        shared_up=shared_up,
        shared_down=shared_down,
        shared=shared,
        mlp=total + shared,
    )


class ReplayMLP(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        self.stages = None

    def forward(self, hidden_states):
        self.stages = expert_forward(hidden_states.reshape(-1, 128), self.weights)
        return self.stages["mlp"].view_as(hidden_states)


def submap(mapping, prefix):
    return {k[len(prefix) :]: v for k, v in mapping.items() if k.startswith(prefix)}


def layer_weights(raw, layer):
    w = submap(raw, f"layers.{layer}.feed_forward.")
    for name in ("up", "down"):
        w[name] = unpack(w[name + "_proj"], w[name + "_proj_scale"])
    return w


def corrected_forward(model, layers, tokens, keep):
    blocks = model.model.layers
    originals = [block.mlp for block in blocks]
    try:
        for i, w in layers.items():
            blocks[i].mlp = ReplayMLP(w)
        logits = model(input_ids=tokens[None], use_cache=False, logits_to_keep=keep).logits[0]
        return logits, {i: blocks[i].mlp.stages for i in layers}
    finally:
        for i in layers:
            blocks[i].mlp = originals[i]


def export_rows(archive, case, e, w, rows):
    selected = torch.tensor(rows)
    slots = e["reduction_order"][selected]
    order = slots[..., None].expand(-1, -1, 128)
    ids = e["ids"][selected].gather(1, slots)
    experts, local = ids.unique(sorted=True, return_inverse=True)
    arrays = dict(
        x=e["input"][selected],
        routes=local.int(),
        gamma=e["gamma"][selected].gather(1, slots),
        scale=w["expert_output_norm.scale"][experts],
        other=w["shared_expert_output_norm.scale"],
        u=w["shared_up_proj"],
        v=w["shared_down_proj"],
        expert_ids=experts,
        tokens=selected,
    )
    for name in ("up", "down"):
        for key in (name + "_proj", name + "_proj_scale"):
            arrays[key] = w[key][experts]
    for key in ("up", "activation", "down", "norm", "routed", "shared_up", "shared_down", "shared", "mlp"):
        expected = e[key][selected]
        arrays[key] = expected.gather(1, order) if expected.ndim == 3 else expected
        arrays["cpu_" + key] = arrays[key]
    for key, tensor in arrays.items():
        value = tensor.view(torch.uint16) if tensor.dtype == BF else tensor
        archive[case + "." + key] = value.contiguous().numpy()


def compare_case(case, phase, expected, actual, w, archive):
    corrected, previous = {}, {}
    for key in KEYS:
        # The independent eager reference allows 2e-6 for FP32. Require exact replay here.
        compare(case + "." + key, expected[key], actual[key])
        corrected[key] = dict(differing=0, max_abs=0.0, count=expected[key].numel())
    if "reduction_order" in expected:
        compare(case + ".reduction_order", expected["reduction_order"], actual["reduction_order"])
    e = dict(expected, reduction_order=actual["reduction_order"])
    old = predict(e, w, w, wave_sum, pairs=True)
    rows = {0}
    for key, value in old.items():
        target = (
            e["shared_down" if key == "fixed_shared_down" else key]
            if key in ("fixed_shared_down", "up", "down", "shared_up", "shared_down")
            else e["mlp"]
        )
        idx = (value != target).nonzero()
        rows.update(idx[:, 0].tolist())
        previous[key] = dict(
            differing=len(idx),
            count=value.numel(),
            max_abs=(value.float() - target.float()).abs().max().item(),
        )
    selected = sorted(rows)
    export_rows(archive, case, e, w, selected)
    return dict(
        phase=phase, tokens=len(e["input"]), exported_rows=selected, corrected=corrected, previous=previous
    )


def sequences(refs):
    for name, keep in (("short", 1), ("window", 5)):
        yield name, "historical", refs[name + ".tokens"], keep
    gen = torch.Generator().manual_seed(SEED)
    for n in HOLDOUTS:
        tokens = torch.randint(1024, 220000, (n,), generator=gen)
        yield "hold" + str(n), "held_out", tokens, min(n, 5)


@torch.inference_mode()
def run(snapshot, directory, output):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    refs = reference(directory)
    raw = load(snapshot)
    model = make_model(raw)
    layers = {i: layer_weights(raw, i) for i in (1, 2, 3)}
    archive, cases, logits = {}, {}, {}
    control = submap(refs, "control.")
    changed = layers[1].copy()
    for key in ("router_bias", "expert_output_norm.scale", "shared_expert_output_norm.scale"):
        changed[key] = control[key]
    cases["control"] = compare_case(
        "control", "historical", control, expert_forward(control["input"], changed), changed, archive
    )
    for name, phase, tokens, keep in sequences(refs):
        eager = observe(model, tokens, keep)
        observed, stages = corrected_forward(model, layers, tokens, keep)
        err = compare(name + ".logits", eager["logits"], observed, 2e-6)
        if phase == "historical":
            compare(name + ".logits", refs[name + ".logits"], observed, 2e-6)
        logits[name] = dict(
            phase=phase,
            tokens=len(tokens),
            input_sha256=digest(tokens.tolist()),
            count=observed.numel(),
            max_abs=err,
            greedy=observed.argmax(-1).tolist(),
        )
        for layer, result in stages.items():
            case = f"{name}.layer{layer}"
            expected = submap(eager, f"layer{layer}.")
            if phase == "historical":
                historical = submap(refs, case + ".")
                for key in KEYS:
                    compare(case + ".saved." + key, historical[key], result[key])
                expected["reduction_order"] = historical["reduction_order"]
            cases[case] = compare_case(case, phase, expected, result, layers[layer], archive)
        print(name, logits[name], flush=True)

    output.mkdir(exist_ok=False, parents=True)
    np.savez(output / "rows.npz", **archive)
    summary = {}
    for phase in ("historical", "held_out"):
        rows = [v for v in cases.values() if v["phase"] == phase]
        summary[phase] = dict(
            cases=len(rows),
            tokens=sum(c["tokens"] for c in rows),
            exported_rows=sum(len(c["exported_rows"]) for c in rows),
            original_model_mlp_differences=sum(c["previous"]["mlp"]["differing"] for c in rows),
            exact_values=sum(m["count"] for c in rows for m in c["corrected"].values()),
            exact_stages=sum(len(c["corrected"]) for c in rows),
        )
    report = dict(
        cases=cases,
        device="cpu",
        qualified=False,
        serving=False,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        capability=torch.backends.cpu.get_cpu_capability(),
        source_sha256=sha(__file__),
        reference_sha256=sha(directory / "reference.safetensors"),
        rows_sha256=sha(output / "rows.npz"),
        seed=SEED,
        holdout_lengths=HOLDOUTS,
        exported_rows=sum(v["exported_rows"] for v in summary.values()),
        logits=logits,
        summary=summary,
    )
    save(output / "report.json", report)
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.snapshot, args.reference, args.output)
