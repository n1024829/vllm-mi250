"""Isolate archived MI210 residuals separately from the frozen CPU parity gate.

The one-ULP writer perturbation is a diagnostic hypothesis. Never use it in
a reference implementation. All variants apply uniformly across histories.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint
from vllm_cdna2.models.mistral5_nano import layer0_probe, stable, weights
from vllm_cdna2.models.mistral5_nano.layer0_probe import ATTN, PREFIX, capture, flatten
from vllm_cdna2.models.mistral5_nano.layer0_study import (
    CONTROL,
    archive,
    check_plan,
    inputs,
    layers,
    require,
    verify_files,
)
from vllm_cdna2.models.mistral5_nano.nano_full import CASES
from vllm_cdna2.models.mistral5_nano.ordered_fp32 import coefficients, write


def refined_rsqrt(d, mode):
    """One Newton correction including the error in the first FP32 product."""
    require(mode == "direct" and d.dtype == torch.float32, "Expected FP32 RMS denominator")
    y = d.sqrt().reciprocal()
    product = d * y
    error = torch.addcmul(-product, d, y)
    residual = torch.addcmul(torch.ones_like(d), -product, y) - error * y
    return torch.addcmul(y, 0.5 * y, residual)


def tree(x, adjacent):
    """Pair adjacent elements or opposite halves at every level."""
    if x.shape[-1] not in (64, 128) or x.dtype != torch.float32:
        raise ValueError("Expected FP32 gate or head rows")
    while x.size(-1) > 1:
        if adjacent:
            x = x[..., ::2] + x[..., 1::2]
        else:
            a, b = x.chunk(2, -1)
            x = a + b
    return x


def tree_step(state, row):
    def unit(t):
        t = t.float()
        return t / tree(t.square(), False).sqrt().clamp_min(1.0e-12)

    def project(key):
        return tree(state * key[:, None, :], False).squeeze(-1)

    state = state * row["log_decay"].exp()[:, None, None]
    keys = unit(row["k"])
    for j in range(3):
        key = keys[:, j]
        error = row["v"][:, j].float() - project(key)
        step = row["beta"][:, j, None] * error
        state = state + step.unsqueeze(-1) * key[:, None, :]
    return (project(unit(row["q"])) * (128**-0.5)).to(cpu.BF), state


def outputs(raw, rows, recurrence, paired, projection):
    state = rows[0]["initial"]
    norm_weight = raw[ATTN + "o_norm.weight"].view(24, 64).float()
    for r in rows:
        if recurrence == "wide":
            y, state = stable.recurrent(
                state,
                r["q"],
                r["k"],
                r["v"],
                r["w_beta"].view(24, 3),
                r["w_decay"],
                raw[ATTN + "decay.A_log"],
                raw[ATTN + "decay.dt_bias"],
            )
        elif recurrence == "tree":
            y, state = tree_step(state, r)
        else:
            y, state = r["readout"], r["memory"]
        x = y.float() * r["gate_silu"]
        mean = tree(x.square(), True) / 64 if paired else x.square().mean(-1, keepdim=True)
        n = (x * (mean + 1.0e-5).sqrt().reciprocal() * norm_weight).to(cpu.BF)
        if projection == "ordered":
            update = cpu.linear(n.view(1, -1), raw, ATTN + "wo")[0]
        else:
            update = weights.precise_bf16(n.view(1, -1), raw[ATTN + "wo.weight"])[0]
        yield y, n, update


def analyze(raw, embeddings, size, expected, projection):
    with patch.object(layer0_probe, "reciprocal_rms", refined_rsqrt):
        rows, trace = capture(raw, embeddings, size, projection, "direct")
    for r in rows:
        require(
            torch.equal(r["factor"], torch.rsqrt(r["denominator"].double()).float()),
            "FP32 refinement differs from the diagnostic control",
        )
    require(flatten(trace, "conv") == flatten(expected, "conv"), "Different projected histories")
    key = PREFIX + "attention_connection.writer."
    gains = coefficients(raw[key + "write_logit"], raw[key + "discount.retention_logit"])
    gains[0, 0] = torch.nextafter(gains[0, 0], torch.tensor(torch.inf))
    target = flatten(expected, "residual")
    variants = {}
    control = None
    for recurrence, paired in (
        ("wide", False),
        ("native", False),
        ("wide", True),
        ("tree", False),
        ("tree", True),
    ):
        label = recurrence + ("_paired" if paired else "")
        observed = list(outputs(raw, rows, recurrence, paired, projection))
        if control is None:
            control = observed
        failures, changes = [], {}
        for j, ((y, n, u), (cy, cn, _), t) in enumerate(zip(observed, control, target, strict=True)):
            res = write(embeddings[j].expand(3, -1), u, gains)
            if fingerprint(res) != t:
                failures.append(j + 1)
            if not torch.equal(n, cn) or not torch.equal(y, cy):
                changes[str(j + 1)] = dict(
                    readout=(y != cy).flatten().nonzero().flatten().tolist(),
                    normalized=(n != cn).flatten().nonzero().flatten().tolist(),
                )
        variants[label] = dict(miss=failures, changed_from_wide=changes, matches=len(rows) - len(failures))
    return variants


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "Use fresh offline output")
    torch.set_num_threads(1)
    plan = check_plan(args.plan.read_bytes(), (args.model / "config.json").read_bytes())
    require(sha(args.control / "summary.json") == CONTROL, "Wrong CPU control")
    c = read(args.control / "summary.json")
    require(
        c["torch"] == torch.__version__ and (not args.ntfs or sha(args.ntfs) == c["ntfs"]),
        "Wrong runtime or checkpoint receipt",
    )
    verify_files(args, plan)
    report = dict(
        cpu_only=True, diagnostic_only=True, writer_ulp=1, refined_rsqrt=True, source=sha(__file__), arms={}
    )
    for projection in ("ordered", "precise"):
        directory = getattr(args, projection)
        source = archive(directory, projection, c)
        arm = dict(summary=source["summary"], cases={})
        report["arms"][projection] = arm
        s = read(directory / "summary.json")
        for case, (_, prompt) in CASES.items():
            path = directory / f"trace-{case}.json"
            ids = c["tokens"][case][:-1]
            require(
                sha(path) == s["traces"][case] and s["passes"][0]["results"][case]["tokens"][:-1] == ids,
                "Different trace or input history",
            )
            records = read(path)
            require([r["layer"] for r in records] == [i for i, _, _ in layers()] * 8, "Incomplete target")
            raw, emb, _ = inputs(args.model, plan, prompt + ids)
            arm["cases"][case] = analyze(raw, emb, len(prompt), records[::44], projection)
        print(
            projection, {k: sum(v[k]["matches"] for v in arm["cases"].values()) for k in arm["cases"]["json"]}
        )
    save(args.out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "plan", "control", "ordered", "precise", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--ntfs", type=Path)
    run(parser.parse_args())
