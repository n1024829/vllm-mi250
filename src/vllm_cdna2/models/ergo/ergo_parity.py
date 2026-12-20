"""CPU investigation of Tiny Ergo's seven historical fixed-input replay cases."""

import argparse
from pathlib import Path

import numpy as np
import torch

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.ergo.tiny_ergo import BF, load, unpack
from vllm_cdna2.models.ergo.tiny_ergo_reference import rms
from vllm_cdna2.models.ergo.tiny_ergo_replay import reference, replay

DRIFT_SHA256 = "b1d48b7be209a4a6f1301246e3ab4900667e259a5e123d8d90b13f9448a437d2"
CASES = ["control"] + [f"{prefix}.layer{i}" for prefix in ("short", "window") for i in (1, 2, 3)]
STAGES = (
    "up",
    "down",
    "shared_up",
    "fixed_shared_down",
    "shared_down",
    "mlp",
    "fixed_routed",
    "fixed_shared",
    "fixed_both",
)


def read_history(path, reference_hash):
    if path is None:
        return {}
    if sha(path) != DRIFT_SHA256:
        raise ValueError("Expected the verified 13 December 2026 drift summary")
    data = read(path)
    rows = {(r["case"], r["stage"]): r for r in data["checks"]}
    if (
        data["reference"] != reference_hash
        or data["original_status"] != "failed"
        or len(data["checks"]) != len(rows)
        or set(rows) != {(case, stage) for case in CASES for stage in STAGES}
    ):
        raise ValueError("Mismatched reference or missing stage")
    return rows


def halves(x):
    while x.size(-1) > 1:
        a, b = x.chunk(2, dim=-1)
        x = a + b
    return x


def wave_sum(x):
    """Model the offline gfx90a reduction for 128 terms in groups of 16."""
    if x.dtype != torch.float32 or x.size(-1) != 128:
        raise ValueError("Expected 128 FP32 operands")
    # Four row_shr instructions, then row_bcast:15, row_bcast:31 and the
    # final sum across two active 64-lane waves. The padded lanes are zero.
    x = halves(x.unflatten(-1, (8, 16))).squeeze(-1)
    for _ in range(3):
        x = x[..., ::2] + x[..., 1::2]
    return x


def grouped_dot(x, matrix, *, pairs):
    """Two models for the shared BF16 GEMM. Group size four was selected retrospectively."""
    y = torch.zeros(len(x), matrix.size(1), dtype=torch.float32)
    for a, b in zip(x.float().split(4, 1), matrix.float().split(4, 0), strict=True):
        p, q, r, s = (a[..., None] * b).unbind(1)
        y += ((p + q) + (r + s)) if pairs else (((p + q) + r) + s)
    return y.bfloat16()


def project(x, bank, ids, reduce):
    chunks = []
    for inputs, experts in zip(x.split(32), ids.split(32), strict=True):
        products = inputs.float().unsqueeze(-2) * bank[experts].float()
        chunks.append(reduce(products).squeeze(-1).bfloat16())
    return torch.cat(chunks)


def normalize(x, weight, reduce):
    x = x.float()
    return (x * torch.rsqrt(reduce(x.square()) / 128 + 1e-12) * weight).bfloat16()


def serial_sum(norm, gamma, order):
    products = norm.float() * gamma[..., None]
    total = torch.zeros_like(products[:, 0])
    for term in products.gather(1, order[..., None].expand_as(products)).unbind(1):
        total += term
    return total.bfloat16()


def difference(a, b, operands=None):
    if (
        a.shape != b.shape
        or a.dtype != BF
        or b.dtype != BF
        or not a.isfinite().all()
        or not b.isfinite().all()
    ):
        raise ValueError("Invalid replay shape, dtype or values")
    idx = (a != b).nonzero()
    counts = dict(count=b.numel(), differing=len(idx), max_abs=(a.float() - b.float()).abs().max().item())
    if operands is not None and len(idx):
        lhs, rhs, ids = operands
        if a.ndim == 3:
            token, slot, channel = idx.T
            left = lhs[token, slot] if lhs.ndim == 3 else lhs[token]
            right = rhs[ids[token, slot], channel]
        else:
            token, channel = idx.T
            left, right = lhs[token], rhs.T[channel]
        dot = (left.double() * right.double()).sum(1)
        delta = (a[tuple(idx.T)].double() - dot).abs() - (b[tuple(idx.T)].double() - dot).abs()
        counts.update(
            model_closer=int((delta < 0).sum()),
            cpu_closer=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
        )
    return counts


def predict(e, banks, weights, reduce, pairs):
    """Use the historical fixed-input boundaries for a single arithmetic hypothesis."""
    x, ids, gamma, order = (e[k] for k in ("input", "ids", "gamma", "reduction_order"))
    scale = weights["expert_output_norm.scale"][ids]
    other = weights["shared_expert_output_norm.scale"]
    u, v = weights["shared_up_proj"], weights["shared_down_proj"]
    up = project(x[:, None], banks["up"], ids, reduce)
    # A fixed CPU activation lets us distinguish up and down projection differences.
    down = project(e["activation"], banks["down"], ids, reduce)
    shared_up = grouped_dot(x, u, pairs=pairs)
    shared_down = grouped_dot(shared_up.relu().square(), v, pairs=pairs)
    fixed = grouped_dot(e["shared_up"].relu().square(), v, pairs=pairs)
    routed = serial_sum(normalize(down, scale, reduce), gamma, order)
    fixed_routed = serial_sum(normalize(e["down"], scale, reduce), gamma, order)
    shared = normalize(shared_down, other, reduce)
    fixed_shared = normalize(e["shared_down"], other, reduce)
    return dict(
        up=up,
        down=down,
        shared_up=shared_up,
        fixed_shared_down=fixed,
        shared_down=shared_down,
        mlp=routed + shared,
        fixed_routed=fixed_routed + shared,
        fixed_shared=routed + fixed_shared,
        fixed_both=fixed_routed + fixed_shared,
    )


def evaluate_case(case, e, w, history, archive):
    if any(replay(w, e, "cpu").values()):
        raise ValueError(f"Original CPU reference changed for {case}")
    x, ids, gamma, order = (e[k] for k in ("input", "ids", "gamma", "reduction_order"))
    scale, other = w["expert_output_norm.scale"][ids], w["shared_expert_output_norm.scale"]
    u, v = w["shared_up_proj"], w["shared_down_proj"]
    base = x @ u.T.contiguous().T
    act = base.relu().square()
    if (
        not torch.equal(base, e["shared_up"])
        or not torch.equal(rms(e["down"], scale), e["norm"])
        or not torch.equal(e["routed"] + e["shared"], e["mlp"])
    ):
        raise ValueError(f"Changed intermediate for {case}")
    banks = {k: unpack(w[k + "_proj"], w[k + "_proj_scale"]) for k in ("up", "down")}
    operands = dict(
        up=(x, banks["up"], ids),
        down=(e["activation"], banks["down"], ids),
        shared_up=(x, u, None),
        fixed_shared_down=(act, v, None),
    )
    variants, stages = {}, {}
    for pairs in (False, True):
        for reduce in (halves, wave_sum):
            candidate = predict(e, banks, w, reduce, pairs)
            if pairs and reduce is wave_sum:
                stages = candidate
            label = reduce.__name__ + ("_pairs" if pairs else "_serial")
            rows = variants[label] = {}
            for stage, value in candidate.items():
                key = "shared_down" if stage == "fixed_shared_down" else stage
                expected = e.get(key, e["mlp"])
                row = rows[stage] = difference(value, expected, operands.get(stage))
                if history:
                    gpu = history[case, stage]
                    # Closeness to the same FP64 dot is extra evidence beyond counts and maxima.
                    row["matches_history"] = all(
                        gpu["device_closer" if k == "model_closer" else k] == n for k, n in row.items()
                    )

    # Localise sensitivity to a single branch, always holding the other branch fixed.
    norm = normalize(e["down"], scale, wave_sum)
    gains = norm.float() * gamma[..., None]
    eager = gains.gather(1, order[..., None].expand_as(gains)).sum(1).bfloat16()
    controls = dict(
        serial_gains=serial_sum(e["norm"], gamma, order) + e["shared"],
        routed_rms=eager + e["shared"],
        shared_rms=e["routed"] + normalize(e["shared_down"], other, wave_sum),
        shared_up_only=e["routed"] + rms(stages["shared_up"].relu().square() @ v.T.contiguous().T, other),
        shared_down_only=e["routed"] + rms(stages["fixed_shared_down"], other),
    )
    controls = {name: difference(value, e["mlp"]) for name, value in controls.items()}
    # Preserve zero-based predicted coordinates, never attribute them to the historical GPU.
    indices = {
        key: (value != e["mlp"]).nonzero().tolist()
        for key, value in stages.items()
        if key in ("mlp", "fixed_both")
    }
    changed = (norm != e["norm"]).nonzero()
    witnesses = []
    for t, slot, col in changed.tolist():
        squares = e["down"][t, slot].float().square()
        witnesses.append(
            dict(
                index=[t, slot, col],
                expert=int(ids[t, slot]),
                cpu_sum=float(squares.sum()),
                wave_sum=float(wave_sum(squares)),
                fp64_sum=float(squares.double().sum()),
                cpu=float(e["norm"][t, slot, col]),
                predicted=float(norm[t, slot, col]),
            )
        )
    # Export just the affected rows and one control row per case for the independent interpreter.
    rows = sorted({0, *(t for t, _ in indices["mlp"])})
    selected = torch.tensor(rows)
    slots = order[selected]
    experts, local = ids[selected].gather(1, slots).unique(sorted=True, return_inverse=True)
    arrays = dict(
        x=x[selected],
        routes=local.int(),
        gamma=gamma[selected].gather(1, slots),
        scale=w["expert_output_norm.scale"][experts],
        other=other,
        u=u,
        v=v,
        shared_up=stages["shared_up"][selected],
        shared_down=stages["shared_down"][selected],
        mlp=stages["mlp"][selected],
        cpu_mlp=e["mlp"][selected],
    )
    for name in ("up", "down"):
        for key in (name + "_proj", name + "_proj_scale"):
            arrays[key] = w[key][experts]
        arrays[name] = stages[name][selected].gather(1, slots[..., None].expand(-1, -1, 128))
    # Require sequential fused execution to be comparable on these selected inputs.
    if not torch.equal(stages["up"][selected].relu().square(), e["activation"][selected]):
        raise ValueError("Routed activation changed. Recompute the sequential down reference.")
    for key, tensor in arrays.items():
        archive[case + "." + key] = (tensor.view(torch.uint16) if tensor.dtype == BF else tensor).numpy()
    return dict(
        cpu_replay_exact=True,
        variants=variants,
        controls=controls,
        predicted_indices=indices,
        routed_rms_witnesses=witnesses,
        exported_rows=rows,
    )


@torch.inference_mode()
def run(snapshot, directory, output, drift=None):
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    torch.set_num_threads(2)
    raw = load(snapshot)
    refs = reference(directory)
    ref_hash = sha(directory / "reference.safetensors")
    history = read_history(drift, ref_hash)
    results, archive = {}, {}
    for case in CASES:
        layer = 1 if case == "control" else int(case[-1])
        prefix = f"layers.{layer}.feed_forward."
        w = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
        e = {k[len(case) + 1 :]: v for k, v in refs.items() if k.startswith(case + ".")}
        if case == "control":
            for key in ("router_bias", "expert_output_norm.scale", "shared_expert_output_norm.scale"):
                w[key] = e[key]
        results[case] = evaluate_case(case, e, w, history, archive)
    summary = {}
    for variant in results["control"]["variants"]:
        rows = [case["variants"][variant] for case in results.values()]
        summary[variant] = dict(
            differing_mlp=sum(r["mlp"]["differing"] for r in rows),
            mismatched_stages=sum(bool(r[s]["differing"]) for r in rows for s in STAGES),
            matching_history=sum(r[s]["matches_history"] for r in rows for s in STAGES) if history else None,
        )
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "rows.npz", **archive)
    save(
        output / "report.json",
        dict(
            device="cpu",
            torch=torch.__version__,
            triton_execution=False,
            qualified=False,
            interpretation="Post-hoc reduction hypotheses. Historical data have no coordinate-level outputs.",
            reference_sha256=ref_hash,
            drift_sha256=sha(drift) if history else None,
            source_sha256=sha(__file__),
            rows_sha256=sha(output / "rows.npz"),
            summary=summary,
            historical_checks=len(history),
            cases=results,
        ),
    )
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--drift", type=Path, help="Optional original drift-verified.json")
    args = cli.parse_args()
    run(args.snapshot, args.reference, args.output, args.drift)
