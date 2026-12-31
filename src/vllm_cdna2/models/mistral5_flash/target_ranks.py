"""One-device logical Flash TP8 target FFN check between two consecutive routed layers."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5.mistral5_probe import sub
from vllm_cdna2.models.mistral5_flash import history
from vllm_cdna2.models.mistral5_flash import rank_graphs as ranks

PREFIX = "layers.5."


def route(x, t, cfg):
    z = cpu.wide_read(
        x, t["shortcut_moe_reader.read_logit"], t["shortcut_moe_pre_norm.weight"], cfg["norm_eps"]
    )
    logits = torch.nn.functional.linear(z.float(), t["gate.weight"].float())
    gains, ids = cpu.route(logits, t["router_biases"], cfg["moe"])
    return z, gains, ids, logits + t["router_biases"].float()


def residual(streams, slots, gains, shared, t, cfg):
    mixed = (slots.float() * gains[..., None]).sum(1).bfloat16()
    norm = cpu.rms(mixed, t["routed_expert_norm.weight"], cfg["norm_eps"])
    update = cpu.linear(norm, t, "routed_expert_up_proj").float() + shared.float()
    retention = cfg["residual"]["wide_residual"]["retention"]["max_forget"]
    return cpu.wide_write(streams, update, t, "ffn_connection", retention)


@torch.inference_mode()
def capture(root, manifest, checksum, layers, expected, output):
    if output.exists() or sha(manifest) != checksum or sha(layers) != expected:
        raise ValueError("Expected new output and pinned CPU controls")
    with safe_open(str(layers), framework="pt", device="cpu") as f:
        if f.metadata() != {"manifest": checksum}:
            raise ValueError("Wrong target layer history")
    trace = read(manifest)
    cfg = model.fixture("flash")[0]["config"]
    bank = target.TargetBank(root, "flash", cap=0)
    if trace["revision"] != bank.lock["revision"] or not 2 <= len(trace["rows"]) <= 8:
        raise ValueError("Unexpected Flash target trace")
    core = history.Core(bank, wait=1)
    t = core.layer(5)
    following = {
        k: core.get("layers.7." + k)
        for k in (
            "shortcut_moe_reader.read_logit",
            "shortcut_moe_pre_norm.weight",
            "gate.weight",
            "router_biases",
        )
    }
    ref = load_file(str(layers))
    values = {"next." + k: v for k, v in following.items()}
    for key in (
        "routed_expert_norm.weight",
        "routed_expert_up_proj.weight",
        "ffn_connection.writer.write_logit",
        "ffn_connection.writer.discount.retention_logit",
    ):
        values["layer." + key] = t[key]
    cache = []
    for i in range(len(trace["rows"])):
        x = ref[f"{i}.4"]
        z, gains, ids, _ = route(x, t, cfg)
        if not torch.equal(ids[0], ref[f"{i}.5.ids"]):
            raise ValueError("Changed layer-five route")
        latent = cpu.linear(z, t, "routed_expert_down_proj")
        experts = ids[0].tolist()
        local = bank.selected(5, experts)
        up, down = (cpu.bank(local, experts, n) for n in (1, 2))
        slots = cpu.expert_slots(latent, ids, experts, up, down, 16.0)
        streams, cache = history._control(x, t, cfg, "*", False, cache, None)
        shared = cpu.wide_read(
            streams, t["ffn_connection.reader.read_logit"], t["ffn_norm.weight"], cfg["norm_eps"]
        )
        inner = cpu.activate(cpu.linear(shared, t, "shared_experts.w1"), 16.0, routed=False)
        common = cpu.linear(inner, t, "shared_experts.w2")
        result = residual(streams, slots, gains, common, t, cfg)
        _, _, order, keys = route(result, following, cfg)
        if not torch.equal(result, ref[f"{i}.5"]) or not torch.equal(order[0], ref[f"{i}.7.ids"]):
            raise ValueError(f"Changed layer-five residual or next route at {i}")
        row = dict(
            latent=latent,
            ids=ids.int(),
            shared=shared,
            slots=slots,
            common=common,
            streams=streams,
            gains=gains,
            result=result,
            order=order,
            keys=keys,
        )
        values.update({f"{i}.{key}": v for key, v in row.items()})
    if bank.fetched or any(trace["ranges"][p.name] != v for p, v in bank.verified.items()):
        raise ValueError("Unverified target ranges")
    save_file(
        {k: v.clone().contiguous() for k, v in values.items()},
        str(output),
        metadata=dict(manifest=checksum, layers=expected, positions=str(len(trace["rows"]))),
    )


def compare(row, output, t, following, cfg):
    if output.shape != (ranks.SIZE,) or output.dtype != torch.float32 or not torch.isfinite(output).all():
        raise ValueError("Invalid reduced FFN output")
    slots = output[: -ranks.DIM].view(1, ranks.SLOTS, ranks.LATENT).bfloat16()
    shared = output[-ranks.DIM :].view(1, -1).bfloat16()
    result = residual(row["streams"], slots, row["gains"], shared, t, cfg)
    _, _, order, keys = route(result, following, cfg)
    return dict(
        slots=ranks.drift(slots, row["slots"]),
        shared=ranks.drift(shared, row["common"]),
        residual=ranks.drift(result, row["result"]),
        next_route=torch.equal(order, row["order"]),
        max_key_error=float((keys - row["keys"]).abs().max()),
    )


def passed(result):
    return (
        result["next_route"]
        and result["max_key_error"] <= 0.1
        and all(result[k]["max_relative_l2"] <= 0.01 for k in ("slots", "shared", "residual"))
    )


@torch.inference_mode()
def check(checkpoint, control, checksum, output):
    if not torch.version.hip or torch.cuda.device_count() != 1 or "MI210" not in torch.cuda.get_device_name():
        raise ValueError("Expected one MI210")
    if output.exists() or sha(control) != checksum:
        raise ValueError("Expected new output and verified CPU capture")
    with safe_open(str(control), framework="pt", device="cpu") as f:
        meta = f.metadata()
    samples = load_file(str(control))
    rows = [sub(samples, f"{i}.") for i in range(int(meta["positions"]))]
    if not 2 <= len(rows) <= 8 or len({tuple(row["ids"].flatten().tolist()) for row in rows}) < 2:
        raise ValueError("Expected changing target routes")
    fixture, lock = model.fixture("flash")
    weights = {}
    for number in (6, 7):
        name = model.shard(number, len(lock["shards"]))
        path = Path(checkpoint) / name
        if sha(path) != lock["shards"][name]["sha256"]:
            raise ValueError("Unverified target checkpoint")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(PREFIX):
                    weights[k] = f.get_tensor(k)
    inputs = [(r["latent"], r["ids"], r["shared"]) for r in rows]
    torch.cuda.reset_peak_memory_stats()
    results = ranks.logical(inputs, weights, prefix=PREFIX)
    report = dict(
        control=checksum,
        revision=lock["revision"],
        device=torch.cuda.get_device_name(),
        hip=torch.version.hip,
        torch=str(torch.__version__),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        checks=[],
    )
    for i, (row, outputs) in enumerate(zip(rows, results, strict=True)):
        for name, value in outputs.items():
            result = compare(row, value, sub(samples, "layer."), sub(samples, "next."), fixture["config"])
            report["checks"].append(dict(position=i, order=name, **result))
            save(output, report)
            if not passed(result):
                raise ValueError(f"Failed {name} at target position {i}")
