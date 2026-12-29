"""CPU interpreter fixtures for ordered GDP. Keep every row, trim independent channels."""

from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano import ordered_device, ordered_fp32
from vllm_cdna2.models.mistral5_nano import ordered_fusion as f
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
from vllm_cdna2.models.mistral5_nano.ordered_fp32 import rms_sum
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_silu


@triton.jit
def gate_probe(G, Table, Y):
    pos = tl.program_id(0) * 64 + tl.arange(0, 64)
    tl.store(Y + pos, f._gate(G, Table, pos))


def exact(actual, expected):
    assert actual.dtype == expected.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    # Interpreter BF16 stores may truncate. Check the final cast on the host.
    assert torch.equal(actual.bfloat16(), expected.bfloat16())


def activation(past, raw, kernel):
    history = torch.cat((past, raw))
    saved = history.clone()
    rows, width = raw.shape
    a, b, c, d = (history.unfold(0, 4, 1).float() * kernel.float()).unbind(-1)
    ref = vector_silu(a + b + c + d)
    result = torch.empty_like(ref)
    f._conv_silu[(width // 128, rows)](
        history, kernel, result, width, 128, f._HIGH, f._LOW, f._POLY, **f.OPTS
    )
    exact(result, ref)
    assert torch.equal(history, saved)
    return history[-3:]


def readout(rows, heads, table):
    x = torch.randn(rows, heads, 64).bfloat16()
    x[0, 0] = 0
    logits = torch.randn_like(x)
    logits[0, 0, :4] = torch.tensor([-0.0, 0.0, -8.0, 8.0])
    weight = torch.randn(heads, 64).bfloat16()
    gate = torch.empty_like(x, dtype=torch.float32)
    words = logits.view(torch.uint16)
    gate_probe[(rows * heads,)](words, table, gate, **f.OPTS)
    exact(gate, table[logits.view(torch.int16).int() & 65535])
    gated = x.float() * gate
    total = rms_sum(gated)
    root = ((total / 64 + 1e-5).double().sqrt()).float()
    scale = root.double().reciprocal().float()
    result = torch.empty_like(gated)
    f._gated_rms[(rows * heads,)](x, words, table, weight, result, heads, **f.OPTS)
    exact(result, gated * scale[..., None] * weight.float())


torch.manual_seed(211)
table = torch.nn.functional.silu(torch.arange(65536).short().view(torch.bfloat16).float())
for width, heads, lengths in [(16896, 24, [1]), (128, 1, [512, 504, 1])]:
    stream = torch.randn(3 + sum(lengths), width).bfloat16()
    taps = torch.randn(width, 4).bfloat16()
    # (a+b)+(c+d) drops the last 1. The ordered left fold keeps it.
    stream[:4, 0] = torch.tensor([2.0**26, 1.0, -(2.0**26), 1.0])
    taps[0] = 1
    taps[1:5] = torch.tensor([0, 0, 0, 1])
    stream[3, 1:5] = torch.tensor([-105, -80, 80, 105])
    pos = 3
    past = stream[:3]
    for size in lengths:
        past = activation(past, stream[pos : pos + size], taps)
        pos += size
        assert torch.equal(past, stream[pos - 3 : pos])
        readout(size, heads, table)

# Exercise production BF16 wrappers with exactly representable results.
tables = Tables({"probe": table}, convolution="vector")
assert not hasattr(tables, "fusion")
past = torch.full((3, 16896), 32, dtype=torch.bfloat16)
raw = past[:1].clone()
taps = torch.ones(16896, 4, dtype=torch.bfloat16)
control, history = tables._mix(past, raw, taps)
mixed = f.conv_silu(torch.cat((past, raw)), taps)
assert torch.equal(control, mixed)
assert torch.equal(history, torch.cat((past, raw))[1:])
assert torch.equal(tables._mix(past, raw, taps)[0], control)
x = torch.ones(1, 24, 64, dtype=torch.bfloat16)
logits = torch.full((1, 1536), 128, dtype=torch.bfloat16)
with patch.object(ordered_device, "rms", ordered_fp32.rms):
    control_rms = tables._readout([x[0]], logits, x[0])
    assert torch.equal(tables._readout(x, logits, x[0]), x)
fused_rms = f.gated_rms(x, logits, tables.gate, x[0])
assert torch.equal(control_rms, fused_rms) and torch.equal(fused_rms, x)
# Unsupported shapes are rejected before any launch.
try:
    f.gated_rms(x, logits.float(), tables.gate, x[0])
except ValueError as exc:
    assert "readout" in str(exc)
else:
    raise AssertionError("gated_rms accepted FP32 logits")
try:
    f.conv_silu(x, x[0])
except ValueError as exc:
    assert "four taps" in str(exc)
else:
    raise AssertionError("conv_silu accepted a non-contiguous Nano shape")

# Flash uses 40 heads and wider channels with the same four-tap arithmetic.
history = torch.full((4, 28160), 32, dtype=torch.bfloat16)
kernel = torch.ones(28160, 4, dtype=torch.bfloat16)
assert torch.equal(f.conv_silu(history, kernel, flash=True), torch.full_like(history[:1], 128))
x = torch.ones(1, 40, 64, dtype=torch.bfloat16)
logits = torch.full((1, 2560), 128, dtype=torch.bfloat16)
assert torch.equal(f.gated_rms(x, logits, tables.gate, x[0], flash=True), x)
