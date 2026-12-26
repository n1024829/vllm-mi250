"""Offline, single-MI210 Flash MTP screen. Synthetic states cannot measure acceptance."""

import argparse
from pathlib import Path

from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5 import mistral5_store as store


def _error(name, actual, reference):
    import torch

    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError(f"{name} layout mismatch")
    delta = actual.cpu().float() - reference.float()
    relative = float(delta.norm() / reference.float().norm().clamp_min(1e-12))
    peak = float(delta.abs().max())
    if not torch.isfinite(delta).all() or relative > 0.01 or (name == "logits" and peak > 0.1):
        raise ValueError(f"{name} mismatch: relative L2 {relative}, max absolute {peak}")
    return dict(relative_l2=relative, max_abs=peak)


def _feedback(cfg, cpu_weights, candidate, depth):
    from vllm_cdna2.models.mistral5 import mistral5_draft as draft
    from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab

    device = candidate["output.weight"].device
    control = draft.inputs(cfg)
    trial = control[0], control[1].to(device), None
    results = []
    for position in range(depth):
        expected = draft.prepare(*control, cpu_weights, cfg)
        step = draft.prepare(*trial, candidate, cfg)
        if step[-1].device != device or step[-1].tolist() != expected[-1].tolist():
            raise ValueError(f"Draft route mismatch at {position}")
        scores, hidden, cache = draft.finish(expected, cpu_weights, cfg, head=vocab.logits)
        logits, h, kv = draft.finish(step, candidate, cfg, head=vocab.logits)
        if any(t.device != device for t in (logits, h, kv)) or len(kv) != position + 1:
            raise ValueError("Unexpected draft device or cache length")
        token, proposed = int(scores.argmax()), int(logits.argmax())
        if proposed != token:
            raise ValueError(f"Draft token mismatch at {position}")
        results.append(
            dict(
                cache_rows=len(kv),
                routes=step[-1].numel(),
                token=proposed,
                kv=_error("kv", kv, cache),
                hidden=_error("hidden", h, hidden),
                logits=_error("logits", logits, scores),
            )
        )
        # Both paths consume their own predictions, hidden rows and cache.
        control, trial = (token, hidden, cache), (proposed, h, kv)
    return results


def run(root):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_probe as probe

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("Expected one visible ROCm device")
    gpu = torch.cuda.get_device_properties(0)
    if "MI210" not in gpu.name or gpu.gcnArchName.split(":")[0] != "gfx90a":
        raise ValueError("Expected MI210")
    with torch.inference_mode():
        # Locked prefix decisions use only the sampled vocabulary. The full
        # vocabulary may change both the first prediction and subsequent routes.
        probe.run_draft("flash", root, None)
        cfg, weights, manifest = store.load(root, "flash")
        free, total = torch.cuda.mem_get_info()
        if free < manifest["size"] + (8 << 30):
            raise ValueError("Insufficient draft and temporary workspace")
        torch.cuda.reset_peak_memory_stats()
        candidate = {key: value.to("cuda:0") for key, value in weights.items()}
        steps = _feedback(cfg, weights, candidate, cfg["mtp"]["depth"])
        return dict(
            model=manifest["model"],
            revision=manifest["revision"],
            draft=digest(manifest),
            device=gpu.name,
            torch=str(torch.__version__),
            hip=torch.version.hip,
            total_bytes=total,
            initial_free_bytes=free,
            weight_bytes=manifest["size"],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            vocabulary_rows=len(weights["output.weight"]),
            synthetic_hidden=True,
            acceptance_measured=False,
            steps=steps,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mi210", action="store_true", required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh private output")
    save(args.output, run(args.root))
