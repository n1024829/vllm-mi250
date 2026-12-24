"""Seeded differential checks for ordered Nano CPU contracts."""

import math
import struct
from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import candidate
from vllm_cdna2.models.mistral5_nano import ordered_fp32 as fp
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_exp, vector_silu, vector_softmax


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_word(x):
    # Round a finite FP32 value to nearest even, independently of torch casting.
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def reduce32(values):
    acc = 0.0
    for v in values:
        acc = f32(acc + v)
    return acc


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_writer_rounds_both_products_before_addition(expanded, dtype):
    gen = torch.Generator().manual_seed(1917)
    x = torch.randn(4, 3, 3072, generator=gen).bfloat16()
    if expanded:
        x = x[:, :1].contiguous().expand(-1, 3, -1)
    gains = torch.tensor([[0.331, 1.125, 0.015625], [0.955, 0.98, 0.99]])
    u = torch.randn(4, 3072, generator=gen).to(dtype)
    # The first stream nearly cancels. Adjacent FP32 words must stay distinct.
    u[:, ::2] = (-x[:, 0, ::2].float() * gains[1, 0] / gains[0, 0]).to(dtype)
    before = x.clone(), u.clone()
    y = fp.write(x, u, gains)
    assert y.shape == x.shape and y.dtype == torch.bfloat16
    assert torch.equal(x, before[0]) and torch.equal(u, before[1])
    write, retain = gains.tolist()
    # Compare signed zero and the complete BF16 payload on all writer columns.
    for row, (streams, update) in enumerate(zip(x.tolist(), u.tolist(), strict=True)):
        for j, stream in enumerate(streams):
            expected = [
                bf16_word(f32(a * retain[j]) + f32(b * write[j])) for a, b in zip(stream, update, strict=True)
            ]
            assert (y[row, j].view(torch.int16).int() & 0xFFFF).tolist() == expected
    if dtype == torch.float32:
        delayed = (x.double() * gains[1, :, None] + u[:, None].double() * gains[0, :, None]).bfloat16()
        assert not torch.equal(y, delayed)


@pytest.mark.parametrize("n", [64, 768, 1536, 3072])
def test_rms_partial_order_and_intermediate_gate_rounding(n):
    gen = torch.Generator().manual_seed(n)
    readout = torch.randn(n, generator=gen).bfloat16()
    logits = torch.randn(n, generator=gen).bfloat16()
    gate = torch.nn.functional.silu(logits.float())
    weight = torch.randn(n, generator=gen).bfloat16()
    x = readout.float() * gate
    values = x.tolist()
    # Match the 16 iterations per partial, then four partials per AVX lane.
    totals = []
    for lane in range(32):
        pieces = [
            reduce32(f32(a * a) for a in values[start + lane : start + 512 : 32])
            for start in range(0, n, 512)
        ]
        totals.append(reduce32(pieces))
    total = reduce32(reduce32(totals[i::8]) for i in range(8))
    assert fp.rms_sum(x).item() == total
    inv = f32(1 / f32(math.sqrt(f32(f32(total / n) + f32(1e-5)))))
    expected = [bf16_word(f32(v * inv) * w) for v, w in zip(values, weight.tolist(), strict=True)]
    result = fp.rms(x, weight)
    assert (result.view(torch.int16).int() & 0xFFFF).tolist() == expected
    assert not torch.equal(result, fp.rms(x.bfloat16(), weight))


def test_four_tap_convolution_keeps_fp32_until_silu(monkeypatch):
    gen = torch.Generator().manual_seed(286)
    rows = 65
    # Orthogonal projections expose the four-tap result to an independent scalar oracle.
    x = torch.eye(rows, dtype=torch.bfloat16)
    g = dict(
        n_v_heads=1,
        n_qk_heads=1,
        qk_head_dim=8,
        v_head_dim=8,
        num_householder=3,
        conv_kernel_size=4,
        decay=dict(lower_bound=None),
    )
    cfg = dict(gdp=g, norm_eps=1e-5)
    tensors = {
        "decay.A_log": torch.zeros(1),
        "decay.dt_bias": torch.zeros(1),
        "o_norm.weight": torch.ones(8),
        "wo.weight": torch.eye(8),
    }
    for name, size in dict(q=8, k=24, v=24, _decay=1, _beta=3, o_gate=8).items():
        tensors["w" + name + ".weight"] = torch.randn(size, rows, generator=gen).bfloat16()
        if name in "qkv":
            tensors[name + "_conv1d.weight"] = torch.randn(size, 4, generator=gen).bfloat16()
    observed = []
    step = cpu.gdp_step

    def collect(state, q, k, v, beta, decay):
        observed.append(torch.cat([q.flatten(), k.flatten(), v.flatten()]))
        return step(state, q, k, v, beta, decay)

    monkeypatch.setattr(cpu, "gdp_step", collect)
    state = None
    for part in x.split([1, 3, 13, 47, 1]):
        _, snapshots = cpu.gdp(part, tensors, cfg, state)
        state = snapshots[-1]
    columns = []
    for key in "qkv":
        for series, taps in zip(
            tensors["w" + key + ".weight"].tolist(), tensors[key + "_conv1d.weight"].tolist(), strict=True
        ):
            padded = [0.0] * 3 + series
            columns.append([reduce32(padded[i + j] * taps[j] for j in range(4)) for i in range(rows)])
    z = torch.tensor(columns).T.contiguous()
    expected = (z.double() / (1 + (-z.double()).exp())).bfloat16()
    assert torch.equal(vector_silu(z).bfloat16(), expected)
    assert torch.equal(torch.stack(observed), expected)
    assert not torch.equal(vector_silu(z.bfloat16().float()).bfloat16(), expected)


def test_gdp_independent_dense_transforms_through_96_updates():
    gen = torch.Generator().manual_seed(947)
    state = torch.randn(1, 64, 128, generator=gen) * 0.02
    control = state[0].double()
    identity = torch.eye(128, dtype=torch.double)
    for i in range(96):
        q = torch.randn(1, 128, generator=gen).bfloat16()
        keys = torch.randn(1, 3, 128, generator=gen).bfloat16()
        values = torch.randn(1, 3, 64, generator=gen).bfloat16()
        beta = torch.rand(1, 3, generator=gen)
        decay = torch.tensor([[-20.0, -1.0, -0.01, 0.0][i % 4]])
        if i % 7 == 0:
            keys[0, 1] = keys[0, 0]
        if i % 11 == 0:
            keys[0, 2].zero_()
        saved = state.clone()
        y, new = fp.recurrent(state, q, keys, values, beta, decay)
        assert torch.equal(state, saved)
        # Expand each delta update into an affine transform of the whole matrix.
        control = control * math.exp(decay.item())
        for j in range(3):
            k = keys[0, j].double()
            k = k / max(float(k.norm()), 1e-12)
            gain = float(beta[0, j])
            control = control @ (identity - gain * torch.outer(k, k)) + gain * torch.outer(
                values[0, j].double(), k
            )
        query = q[0].double()
        read = control @ (query / query.norm()) / math.sqrt(128)
        torch.testing.assert_close(new[0].double(), control, atol=2e-6, rtol=0)
        # Compare the BF16 readout to its FP64 value with one rounding allowance.
        torch.testing.assert_close(y[0].double(), read, atol=1e-6, rtol=2**-8)
        state = new


def test_scrambled_sparse_rows_with_poisoned_padding_and_mixed_widths():
    lengths = [1, 7, 8, 9, 255, 256, 257, 2048, 4096, 0]
    width = 2048
    gen = torch.Generator().manual_seed(198)
    physical = torch.randperm(len(lengths) * 256, generator=gen).reshape(len(lengths), 256).int() + 1
    requests = torch.arange(len(lengths), dtype=torch.int32)
    requests[-1] = -1
    batch = SimpleNamespace(requests=requests, ends=torch.tensor(lengths), maximum=4096, table=physical)
    kv = torch.full((physical.numel() + 1, 16, 1), torch.nan)
    # Give inactive page-table entries impossible offsets. Pad request uses the null page.
    for i, count in enumerate(lengths):
        pos = torch.arange(count)
        kv[physical[i, pos // 16], pos % 16, 0] = torch.randn(count, generator=gen) * 9
        physical[i, (count + 15) // 16 :] = len(kv) + 10
    pages = SimpleNamespace(p=16, kv=kv)
    ids = torch.full((len(lengths), width), -1, dtype=torch.int32)
    ids[-2] = torch.randperm(4096, generator=gen)[:width]
    gathered, live = candidate.gather(pages, batch, ids, 0, width)
    score = gathered.transpose(-1, -2).masked_fill(~live[:, None], torch.nan)
    probs = vector_softmax(score, live)[:, 0]
    assert torch.isfinite(probs).all() and not probs[~live].any()
    for i, count in enumerate(lengths):
        if not count:
            assert probs[i, 0] == 1 and gathered[i].count_nonzero() == 0
            continue
        selected = range(count) if count <= width else ids[i].tolist()
        scores = torch.stack([kv[physical[i, j // 16], j % 16, 0] for j in selected])
        count = len(selected)
        assert torch.equal(score[i, 0, :count], scores)
        torch.testing.assert_close(
            probs[i, :count].double(), scores.double().softmax(0), rtol=3e-6, atol=1e-8
        )
        # Check the FP32 reduction tree separately from the exponential approximation.
        weights = vector_exp(scores - scores.max()).tolist()
        lanes = [reduce32(weights[j::8]) for j in range(8)]
        for stride in (4, 2, 1):
            lanes = [f32(lanes[j] + lanes[j + stride]) for j in range(stride)]
        scale = f32(1 / (reduce32(weights) if count < 8 else lanes[0]))
        assert probs[i, :count].tolist() == [f32(w * scale) for w in weights]


def test_recurrent_owners_survive_permutation_cancellation_and_zero_keys():
    # Axis-aligned keys turn the dense recurrence into exact scalar replacements.
    # Repeated columns exercise ordered overwrite, even on slots reused midstream.
    gen = torch.Generator().manual_seed(2099)
    slots = torch.zeros(4, 64, 128)
    owners = [0, 1, 2, 3]
    reference = {i: torch.zeros(64, 128) for i in owners}
    for tick in range(32):
        if tick and tick % 5 == 0:
            slot = tick % 4
            del reference[owners[slot]]
            owners[slot] = tick
            slots[slot].zero_()
            reference[tick] = torch.zeros(64, 128)
        order = torch.randperm(4, generator=gen)[: 1 + tick % 4]
        n = len(order)
        q = torch.zeros(n, 128, dtype=torch.bfloat16)
        keys = torch.zeros(n, 3, 128, dtype=torch.bfloat16)
        values = torch.randint(-8, 9, (n, 3, 64), generator=gen).bfloat16()
        beta = torch.ones(n, 3)
        beta[:, 1] = 0.5
        expected = []
        for j, slot in enumerate(order.tolist()):
            state = reference[owners[slot]]
            col = (tick + slot) % 7
            keys[j, :2, col] = 1
            # The third key is zero, so its nonzero value has no effect.
            state[:, col] = (values[j, 0].float() + values[j, 1].float()) / 2
            if tick % 6:
                q[j, col] = 1
                expected.append(state[:, col] / math.sqrt(128))
            else:
                expected.append(torch.zeros(64))
        y, updated = fp.recurrent(slots[order], q, keys, values, beta, torch.zeros(n))
        assert torch.equal(y, torch.stack(expected).bfloat16())
        slots[order] = updated
        for slot, owner in enumerate(owners):
            assert torch.equal(slots[slot], reference[owner])
