"""Bounded, single-process instrumentation for the real Nano layer-zero block.

No plugin changes. The optional projection callback runs only on decode
Q, K and V. The gate and output norm keep their usual implementation.
norm keep their usual implementation. All captured tensors are private.
"""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint
from vllm_cdna2.models.mistral5_nano import model, weights
from vllm_cdna2.models.mistral5_nano.gdp_probe import difference, prefixes
from vllm_cdna2.models.mistral5_nano.nano_full import layer_observer, require
from vllm_cdna2.models.mistral5_nano.parity import pools, prepared

PREFIX = "layers.0."
ATTN = PREFIX + "attention."


def reciprocal_rms(denominator, mode):
    if mode == "native":
        return torch.rsqrt(denominator)
    if mode == "direct":
        # One rounding to float32 for the reciprocal square root.
        return torch.rsqrt(denominator.double()).float()
    if mode == "split":
        # Force a float32 rounding between square root and reciprocal.
        return denominator.double().sqrt().float().double().reciprocal().float()
    raise ValueError("Unknown RMS mode")


def read_stages(streams, logits, weight, eps, mode):
    gains = logits.float().sigmoid().to(cpu.BF)
    mixed = (streams.float() * gains.float()[:, None]).sum(-2).to(cpu.BF)
    x = mixed.float()
    mean = x.square().mean(-1, keepdim=True)
    denominator = mean + eps
    factor = reciprocal_rms(denominator, mode)
    before = x * factor * weight.float()
    return dict(
        mixed=mixed,
        mean=mean,
        denominator=denominator,
        factor=factor,
        before_cast=before,
        x=before.to(cpu.BF),
    )


def changes(left, right):
    require(left.keys() == right.keys(), "Incomplete stage capture")
    result = {}
    for key, value in left.items():
        d = difference(value, right[key])
        if d["unequal"]:
            result[key] = d
    return result


def compare_rows(control, rows):
    return [changes(a, b) for a, b in zip(control, rows, strict=True)]


def trace_matches(trace, archived):
    return {
        k: [a == b for a, b in zip(flatten(trace, k), flatten(archived, k), strict=True)]
        for k in ("conv", "memory", "residual")
    }


def flatten(trace, key):
    return [v for row in trace for v in (row[key] if key == "residual" else [row[key]])]


def recurrent_inputs(row):
    return tuple(row[k] for k in ("initial", "q", "k", "v", "beta", "log_decay"))


def fixed_updates(row, device):
    # These are post-SiLU keys and values, transformed beta and log decay.
    # Keep the same incoming state even when examining a later token.
    args = [x.to(device).contiguous() for x in recurrent_inputs(row)]
    return {k: v.cpu() for k, v in prefixes(*args).items()}


def fixed_stages(row, raw):
    """Restart each operation from the CPU operand, avoiding accumulated drift."""
    weight = raw[PREFIX + "attention_norm.weight"]

    def operand(key):
        return row[key].to(weight.device)

    x = operand("mixed").float()
    mean = x.square().mean(-1, keepdim=True)
    factor = torch.rsqrt(operand("denominator"))
    before = x * operand("factor") * weight.float()
    history = torch.cat((operand("history_in"), operand("history")[-1:]))
    kernel = torch.cat([raw[ATTN + k + "_conv1d.weight"] for k in "qkv"])
    conv = (history.unfold(0, 4, 1).float() * kernel.float()).sum(-1)[0]
    decay = cpu.decay_logits(raw[ATTN + "decay.A_log"], operand("w_decay"), raw[ATTN + "decay.dt_bias"], None)
    gated = operand("readout").float() * operand("gate_silu")
    norm = cpu.rms(gated[None], raw[ATTN + "o_norm.weight"].view(24, 64))
    actual = dict(
        mean=mean,
        denominator=operand("mean") + 1.0e-5,
        factor=factor,
        before_cast=before,
        x=operand("before_cast").to(cpu.BF),
        conv_sum=conv,
        conv_silu=model.F.silu(operand("conv_sum")),
        beta=operand("w_beta").view(24, 3).float().sigmoid(),
        log_decay=decay,
        gate_silu=model.F.silu(operand("wo_gate").float().view(24, 64)),
        wo_input=norm.flatten(),
    )
    return changes({k: row[k] for k in actual}, actual)


def capture(raw, embeddings, prompt_size, projection, mode="native", fixed=None, *, decode_project=None):
    """Observe each one-row GDP window while retaining the real prefill shape."""
    device = embeddings.device
    require(projection in ("ordered", "precise"), "Unknown projection")
    bank = weights.Bank(device, 0, 1, False)
    bank.values = prepared(raw) if device.type == "cpu" else raw
    bank.serial_projections = True
    bank.precise_bf16 = projection == "precise"
    rows, trace = [], []
    bank.observer = layer_observer(trace)
    linear, wide_read, window = bank.linear, cpu.wide_read, model.gdp_window
    silu, step = model.F.silu, cpu.gdp_step

    def read(streams, logits, weight, eps):
        fields = read_stages(streams, logits, weight, eps, mode)
        if mode == "native":
            require(
                torch.equal(fields["x"], wide_read(streams, logits, weight, eps)),
                "Instrumented RMS differs from block",
            )
        if fixed is not None:
            fields["x"] = torch.stack([r["x"] for r in fixed[len(rows) : len(rows) + len(streams)]]).to(
                device
            )
        rows.extend({k: t[i] for k, t in fields.items()} for i in range(len(streams)))
        return fields["x"]

    def project(x, name):
        key = name.split(".")[-1]
        if decode_project is not None and index > prompt_size and key in ("wq", "wk", "wv"):
            y = decode_project(x, raw[name + ".weight"], key)
        elif x.is_cuda and projection == "ordered":
            from vllm_cdna2.models.mistral5_nano.ordered_mv import project as ordered

            y = ordered(x, raw[name + ".weight"])
        else:
            y = linear(x, name)
        if key == "wo":
            current["wo_input"] = x[0]
        current[key] = y[0]
        return y

    def activation(x):
        y = silu(x)
        if x.ndim == 2:
            current.update(conv_sum=x[0], conv_silu=y[0])
        else:
            current["gate_silu"] = y[0]
        return y

    def cpu_step(state, q, k, v, beta, decay):
        current.update(q=q, k=k, v=v, beta=beta, log_decay=decay)
        y, memory = step(state, q, k, v, beta, decay)
        current["readout"] = y
        return y, memory

    def gpu_step(q, k, v, beta, decay, initial, states, out):
        current.update(q=q[0], k=k[0], v=v[0], beta=beta[0], log_decay=decay[0])
        launch(q, k, v, beta, decay, initial, states, out)
        current["readout"] = out[0]

    def observe(w, a, x, conv, state):
        nonlocal index, current
        require(a == ATTN and len(x) == 1, "Expected one layer-zero row")
        current = rows[index]
        index += 1
        current.update(history_in=conv.clone(), initial=state.clone())
        output, history, states = window(w, a, x, conv, state)
        current.update(history=history.clone(), memory=states[0].clone())
        return output, history, states

    cache, index, current = None, 0, None
    with ExitStack() as stack:
        stack.enter_context(patch.object(cpu, "wide_read", read))
        stack.enter_context(patch.object(bank, "linear", project))
        stack.enter_context(patch.object(model, "gdp_window", observe))
        stack.enter_context(patch.object(model.F, "silu", activation))
        if embeddings.is_cuda:
            from vllm_cdna2.models.mistral5 import mistral5_launch

            launch = mistral5_launch.recurrent
            stack.enter_context(patch.object(mistral5_launch, "recurrent", gpu_step))
        else:
            stack.enter_context(patch.object(cpu, "gdp_step", cpu_step))
        for end in range(prompt_size, len(embeddings) + 1):
            start = index
            cache, meta = pools("M", start, end, cache)
            if embeddings.is_cuda and start == 0:
                cache = tuple(t.to(device) for t in cache)
            streams = embeddings[start:end, None, :].expand(-1, 3, -1)
            result = model.block(bank, PREFIX, "M", False, streams, cache, meta, lambda t: t)
            require(index == end, "Missing GDP rows")
            for i, output in enumerate(result, start):
                rows[i]["residual"] = output
    for i, row in enumerate(rows):
        for k, t in row.items():
            row[k] = t.detach().cpu().contiguous().clone()
            require(torch.isfinite(row[k]).all(), f"Non-finite {k} at row {i}")
        if i:
            require(
                torch.equal(row["initial"], rows[i - 1]["memory"])
                and torch.equal(row["history_in"], rows[i - 1]["history"]),
                "Discontinuous history",
            )
        else:
            require(not row["initial"].any() and not row["history_in"].any(), "Dirty initial state")
        if i >= prompt_size - 1:
            snapshot = trace[i + 1 - prompt_size]
            require(
                all(
                    fingerprint(row[k]) == snapshot[field]
                    for k, field in (("memory", "memory"), ("history", "conv"))
                ),
                "Bad snapshot copy",
            )
    return rows, trace
