# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _quantize_rows, _round_e2m1, _round_e4m3, project

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and current_platform.is_device_capability(90)),
    reason="CDNA2 expert projection",
)


def round_nv(x):
    # Round each magnitude to its nearest FP4 value; choose even code on ties.
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    distances = (x.abs().clamp(max=6)[..., None] - levels).abs()
    even = distances[..., ::2].min(-1)
    odd = distances[..., 1::2].min(-1)
    index = torch.where(
        even.values <= odd.values, 2 * even.indices, 2 * odd.indices + 1
    )
    rounded = levels[index] * x.sign()
    return torch.where(x == 0, x, rounded)


def activation_reference(x, nv):
    """The NV branch bit-mirrors `_quantize_rows`' fp32 arithmetic: the same
    reciprocal chain, the same expression order, and the checkpoint's
    adjacent-pair MAE reduction and tie rule. Two roundings of the same
    target are not interchangeable — the first gfx90a T2 run (2026-11-29)
    showed that an oracle which merely rounds the same target differently
    (`peak / (outer * 6)`, a division for the dequant scale, and torch's
    `.sum` order) flips rare blocks at e4m3/e2m1 boundaries, and a single
    flipped block dwarfs the reconstruction tolerance.

    Since `0016` the kernel's three reciprocals are `_rn_div` sites: the
    quotient computed in f64 and rounded once to f32, which IS the
    correctly-rounded fp32 quotient for f32 operands. Torch's
    python-scalar/fp32-tensor division is not that quotient — measured
    1 ulp off the correctly-rounded value at 25 of 65 production rows
    (2026-12-10; the whole `cdna2-prodshape` failure reproduces
    bit-exactly on a GPU-less host from the gates' CPU-seeded inputs:
    202 mismatched stored elements at rows=65, 5 of them outside both
    exact chains, 64 downstream). The three sites below therefore
    compute the f64 quotient and round once, mirroring `_rn_div`; every
    other op (the products, the e4m3/e2m1 rounding, the error
    reduction) is exact or already bit-mirrored."""
    x = x.float()
    if nv:
        amax = x.abs().amax(1)
        blocks = x.unflatten(-1, (-1, 16))
        # `_quantize_rows`: enc = _rn_div(1536, amax); outer = amax * (1/1536).
        # The three divisions are the _rn_div form (f64 quotient, one
        # rounding to f32): torch's scalar/tensor fp32 division lands
        # 1 ulp off the correctly-rounded quotient often enough to flip
        # e2m1 ties at production shapes.
        enc = torch.minimum(
            (1536.0 / amax.double()).float(),
            torch.full_like(amax, 3.4028234663852886e38),
        )
        dec = (1.0 / enc.double()).float()
        outer = amax * (1.0 / 1536.0)
        peak = blocks.abs().amax(-1, keepdim=True)
        candidates = []
        for factor in (1.0 / 6.0, 0.25):
            scale = (
                (peak * (enc[:, None, None] * factor))
                .clamp(max=448)
                .to(torch.float8_e4m3fn)
                .float()
            )
            inv = torch.minimum(
                (1.0 / (scale * dec[:, None, None]).double()).float(),
                torch.full_like(scale, 3.4028234663852886e38),
            )
            candidates.append(round_nv(blocks * inv) * scale)
        six, four = candidates
        err6 = (six * outer[:, None, None] - blocks).abs()
        err4 = (four * outer[:, None, None] - blocks).abs()
        for width in (3, 2, 1, 0):
            err6 = err6.unflatten(-1, (1 << width, 2))
            err6 = err6[..., 0] + err6[..., 1]
            err4 = err4.unflatten(-1, (1 << width, 2))
            err4 = err4[..., 0] + err4[..., 1]
        return torch.where(err4 < err6, four, six).flatten(1), amax
    blocks = x.unflatten(-1, (-1, 32))
    raw = blocks.abs().amax(-1, keepdim=True) / 448
    scale = raw.clamp_min(2.0**-127).log2().ceil().exp2()
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(1), None


def activation_division_chain(x):
    """The NV quantisation target computed through the division-form dequant
    (`round_nv(blocks / unit)`, `unit = scale * outer`) instead of the
    kernel's reciprocal form (`round_nv(blocks * inv)`, `inv = 1/(scale*dec)`).

    gfx90a has no exact fp32 division: `tl.div_rn` compiles to a `v_rcp_f32`
    plus Newton refinement sequence (offline-compiling `_quantize_rows` for
    gfx90a emits 42 `v_rcp_f32` and no `v_div_f32`), so no CPU fp32 chain is
    bit-reproducible with the kernel's arithmetic. At elements whose dequant
    argument sits within ~1 ulp of an e2m1 rounding boundary, that difference
    changes the stored code. Both gfx90a T2 runs prove the envelope: the .7
    run (kernel vs the division-form oracle) failed only where the .8 run
    (kernel vs the source-chain oracle) passed and vice versa, and at every
    such element the kernel's stored value equalled one of the two exact
    chains. The tests below demand the source chain everywhere and accept
    either chain exactly at the elements where the two disagree."""
    x = x.float()
    amax = x.abs().amax(1)
    blocks = x.unflatten(-1, (-1, 16))
    outer = amax[:, None, None] / 1536
    safe_outer = outer.masked_fill(outer == 0, 1)
    peak = blocks.abs().amax(-1, keepdim=True)
    candidates = []
    for maximum in (6, 4):
        scale = (
            (peak / (safe_outer * maximum))
            .clamp(max=448)
            .to(torch.float8_e4m3fn)
            .float()
        )
        unit = scale * outer
        candidates.append(
            round_nv(blocks / unit.masked_fill(unit == 0, 1)) * scale
        )
    six, four = candidates
    better = (four * outer - blocks).abs().sum(-1, keepdim=True) < (
        six * outer - blocks
    ).abs().sum(-1, keepdim=True)
    return torch.where(better, four, six).flatten(1), amax


def nv_quantization_envelope(x):
    """(source-chain act, division-chain act, ambiguous mask, row max)."""
    act, amax = activation_reference(x, True)
    alt, _ = activation_division_chain(x)
    return act, alt, act != alt, amax


@pytest.mark.parametrize("nv", [True, False])
@pytest.mark.parametrize("repeat", [1, 2, 8])
@pytest.mark.parametrize("n,k", [(64, 128), (2304, 2304)])
def test_packed_projection_with_remote_and_padded_slots(nv, repeat, n, k):
    device = "cuda"
    gen = torch.Generator().manual_seed(32)
    r = 24
    x = torch.randn(r // repeat, k, generator=gen).bfloat16()
    x[1].zero_()
    local_slots = ([0, 4, 6, 9, 12, 15, 17], [1, 2, 7, 10, 18, 19])
    packed_rows = torch.tensor(
        [v for slots in local_slots for v in [*slots, *([r] * (16 - len(slots)))]],
        dtype=torch.int32,
    )
    routing = tuple(
        t.to(device)
        for t in (
            packed_rows,
            torch.tensor([1, 0, -1], dtype=torch.int32),
            torch.tensor([32], dtype=torch.int32),
        )
    )
    if nv:
        weight = torch.randint(256, (2, n, k // 2), dtype=torch.uint8, generator=gen)
        scale = (torch.rand(2, n, k // 16, generator=gen) + 0.2).to(torch.float8_e4m3fn)
        codes = torch.stack((weight & 15, weight >> 4), -1).flatten(-2).long()
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )
        w = lut[codes] * scale.float().repeat_interleave(16, -1)
        wa, den = torch.tensor([7.0, 11.0]), torch.tensor([16.0])
    else:
        weight = torch.randn(2, n, k, generator=gen).to(torch.float8_e4m3fn)
        scale = torch.randint(
            122, 129, (2, n, k // 32), generator=gen, dtype=torch.uint8
        )
        w = weight.float() * (scale.float() - 127).exp2().repeat_interleave(32, -1)
        wa = den = None
    if nv:
        # Gate the quantisation to the two-chain envelope first: the kernel
        # must match the source chain everywhere except at e2m1-boundary
        # elements, where either exact chain is accepted (see
        # `activation_division_chain`). The projection reference is then
        # built from the kernel's own quantised activations, so the
        # comparison below gates the grouped GEMM, routing and epilogue
        # without any quantisation-chain ambiguity.
        x_dev = x.to(device)
        kernel_act = torch.empty_like(x_dev, dtype=torch.float16)
        kernel_row_max = x_dev.new_empty(x.shape[0], dtype=torch.float32)
        _quantize_rows[(x.shape[0],)](
            x_dev,
            kernel_act,
            kernel_row_max,
            k,
            triton.next_power_of_2(k),
            True,
            enable_fp_fusion=False,
        )
        source_act, alt_act, ambiguous, rowmax = nv_quantization_envelope(x)
        stored = kernel_act.float().cpu()
        assert torch.equal(kernel_row_max.cpu(), rowmax)
        outside = (stored != source_act) & ~ambiguous
        assert not outside.any(), (
            f"kernel NV quantisation left the two-chain envelope at "
            f"{int(outside.sum())} elements"
        )
        assert ((stored == source_act) | (stored == alt_act)).all(), (
            "kernel value matches neither exact chain at a boundary element"
        )
        act = stored
    else:
        act, rowmax = activation_reference(x, nv)
    ref = torch.zeros(r, n, dtype=torch.bfloat16)
    for expert, slots in zip((1, 0), local_slots):
        src = torch.tensor(slots) // repeat
        y = act[src].double() @ w[expert].double().T
        if nv:
            y *= (rowmax[src] * wa[expert] / (1536 * den))[:, None]
        ref[slots] = y.bfloat16()
    actual = project(
        x.to(device),
        weight.to(device),
        scale.to(device),
        None if wa is None else wa.to(device),
        None if den is None else den.to(device),
        routing,
        r,
        repeat,
    )
    torch.testing.assert_close(actual.cpu().float(), ref.float(), rtol=0.008, atol=1e-5)
    again = project(
        x.to(device),
        weight.to(device),
        scale.to(device),
        None if wa is None else wa.to(device),
        None if den is None else den.to(device),
        routing,
        r,
        repeat,
    )
    assert torch.equal(actual.view(torch.int16), again.view(torch.int16))


@triton.jit
def _rounding_kernel(X, E2, E4, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask, other=0)
    tl.store(E2 + offsets, _round_e2m1(x), mask)
    tl.store(E4 + offsets, _round_e4m3(x), mask)


def test_rounding_helpers_exhaustive_over_finite_bf16():
    """Every finite BF16 value, including signed zero and subnormals."""
    bits = torch.arange(1 << 16, dtype=torch.int32)
    values = (bits << 16).view(torch.float32)
    finite = torch.isfinite(values)
    bits, values = bits[finite], values[finite]
    values = values.cuda()
    e2 = torch.empty_like(values)
    e4 = torch.empty_like(values)
    _rounding_kernel[(triton.cdiv(values.numel(), 1024),)](
        values, e2, e4, N=values.numel(), BLOCK=1024, enable_fp_fusion=False
    )

    ref_e2 = round_nv(values)
    ref_e4 = values.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    assert torch.equal(e2, ref_e2)
    assert torch.equal(e4, ref_e4)
    assert torch.equal(e2.view(torch.int32), ref_e2.view(torch.int32))
    assert torch.equal(e4.view(torch.int32), ref_e4.view(torch.int32))


def test_rounding_helpers_propagate_nonfinite_and_preserve_signed_zero():
    values = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0],
        device="cuda",
    )
    e2 = torch.empty_like(values)
    e4 = torch.empty_like(values)
    _rounding_kernel[(1,)](
        values, e2, e4, N=values.numel(), BLOCK=8, enable_fp_fusion=False
    )
    assert torch.isnan(e2[:3]).all()
    assert torch.isnan(e4[:3]).all()
    assert torch.equal(torch.signbit(e2[3:5]), torch.signbit(values[3:5]))
    assert torch.equal(torch.signbit(e4[3:5]), torch.signbit(values[3:5]))
    assert e2[5] == 1 and e4[5] == 1


@pytest.mark.parametrize("nv", [True, False])
def test_activation_quantization_rejects_nonfinite_rows(nv):
    values = torch.tensor(
        [
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            [-float("inf"), 1.0],
            [float("nan"), float("nan")],
        ],
        device="cuda",
    )
    values = values.repeat(1, 64)
    act = torch.empty_like(values, dtype=torch.float16 if nv else torch.bfloat16)
    row_max = torch.empty(4, device="cuda", dtype=torch.float32)
    _quantize_rows[(4,)](
        values,
        act,
        row_max,
        128,
        128,
        nv,
        enable_fp_fusion=False,
    )
    assert torch.isnan(act.float()).all()
    assert torch.isnan(row_max).all()


@pytest.mark.parametrize("nv", [True, False])
@pytest.mark.parametrize("rows", [1, 17])
@pytest.mark.parametrize("k", [128, 2304])
def test_activation_quantization_reconstruction(nv, rows, k):
    torch.manual_seed(73)
    x = torch.randn(rows, k, device="cuda").bfloat16()
    x[0].zero_()
    if rows > 1:
        x[1] *= 1e-3
        x[-1] *= 100
    act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
    row_max = torch.empty(rows, device="cuda", dtype=torch.float32)
    _quantize_rows[(rows,)](
        x,
        act,
        row_max,
        k,
        triton.next_power_of_2(k),
        nv,
        enable_fp_fusion=False,
    )
    if nv:
        # Same envelope gate as the projection test: the kernel must match
        # the source chain everywhere except at e2m1-boundary elements,
        # where either exact chain is accepted. row_max is an exact maximum
        # reduction and stays bit-compared.
        ref, alt, ambiguous, ref_max = nv_quantization_envelope(x)
        torch.testing.assert_close(row_max, ref_max, atol=0, rtol=0)
        stored = act.float()
        outside = (stored != ref) & ~ambiguous
        assert not outside.any(), (
            f"kernel NV quantisation left the two-chain envelope at "
            f"{int(outside.sum())} elements"
        )
        assert ((stored == ref) | (stored == alt)).all(), (
            "kernel value matches neither exact chain at a boundary element"
        )
    else:
        ref, ref_max = activation_reference(x, False)
        torch.testing.assert_close(
            act.float(), ref.to(act.dtype).float(), atol=1e-5, rtol=1e-2
        )


def apply_nvfp4_outer_scale(values, row_max, weight_amax, denominator):
    """Apply one projection's combined activation/weight outer scale."""
    scale = row_max * weight_amax / (1536 * denominator)
    return values * scale.reshape((-1,) + (1,) * (values.ndim - 1))


def _dequant_weight(weight, scale, nv):
    """Decode local weight values; outer scales are applied after each GEMM."""
    if nv:
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=weight.device,
        )
        codes = torch.stack((weight & 15, weight >> 4), -1).flatten(-2).long()
        return lut[codes] * scale.float().repeat_interleave(16, -1)
    return weight.float() * (scale.float() - 127).exp2().repeat_interleave(32, -1)


def make_cdna2_moe(nv):
    """Complete routing, both packed GEMMs, SiTU, top-k combine and output dtype."""
    from vllm_cdna2.models.inkling2.backend.moe import Cdna2MoE

    torch.manual_seed(91)
    config = Inkling2ModelConfig(
        hidden_size=64,
        intermediate_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
    )
    with torch.device("cuda"):
        moe = Cdna2MoE(config, nvfp4=nv)
        for name, param in moe.named_parameters():
            if name.endswith("_weight"):
                shape = param.shape
                if nv:
                    value = torch.randint(
                        256, shape, dtype=torch.uint8, device="cuda"
                    )
                else:
                    value = torch.randn(shape, device="cuda").to(torch.float8_e4m3fn)
            elif name.endswith("_weight_scale"):
                if nv:
                    value = (torch.rand(param.shape, device="cuda") + 0.2).to(
                        torch.float8_e4m3fn
                    )
                else:
                    value = torch.randint(
                        122, 129, param.shape, dtype=torch.uint8, device="cuda"
                    )
            elif name.endswith("_weight_amax"):
                value = torch.rand(param.shape, device="cuda") * 20 + 5
            elif name.endswith("_outer_scale_denominator"):
                value = torch.tensor([16.0], device="cuda")
            elif name == "gate.weight":
                value = (torch.randn(param.shape, device="cuda") * 0.05).bfloat16()
            elif name == "gate.bias":
                value = torch.randn(param.shape, device="cuda") * 0.01
            else:
                raise AssertionError(name)
            param.weight_loader(param, value)

    return moe, config


@pytest.mark.parametrize("nv", [True, False])
def test_cdna2_moe_layer_matches_fp64_reference(dist_init, nv):
    moe, config = make_cdna2_moe(nv)
    x = torch.randn(5, config.hidden_size, device="cuda").bfloat16()
    actual = moe(x)
    gate = moe.gate
    logits = x.double() @ gate.weight.double().T
    ids = torch.argsort(
        logits.sigmoid() + gate.bias.double(), dim=-1, descending=True, stable=True
    )[:, : gate.topk]
    selected = torch.nn.functional.logsigmoid(logits.gather(1, ids))
    gamma = selected.softmax(-1) * gate.route_scale
    quantized_x, input_row_max = activation_reference(x, nv)
    if nv:
        assert torch.isfinite(input_row_max).all()
        assert (input_row_max > 0).all()
        assert torch.equal(
            moe.experts.w13_weight_outer_scale_denominator,
            moe.experts.w2_weight_outer_scale_denominator,
        )
        assert (moe.experts.w13_weight_outer_scale_denominator == 16).all()
        assert (moe.experts.w13_weight_amax > 0).all()
        assert (moe.experts.w2_weight_amax > 0).all()

    def weight(name, expert):
        w = getattr(moe.experts, f"{name}_weight")[expert]
        s = getattr(moe.experts, f"{name}_weight_scale")[expert]
        return _dequant_weight(w, s, nv).double()

    ref = torch.zeros_like(x, dtype=torch.float64)
    for token in range(x.shape[0]):
        for slot in range(gate.topk):
            expert = ids[token, slot].item()
            pairs = quantized_x[token].double() @ weight("w13", expert).T
            if nv:
                pairs = apply_nvfp4_outer_scale(
                    pairs,
                    input_row_max[token],
                    moe.experts.w13_weight_amax[expert],
                    moe.experts.w13_weight_outer_scale_denominator,
                )
            pairs = pairs.bfloat16().double()
            g, u = pairs[0::2], pairs[1::2]
            # SiTU gates on the sigmoid of the RAW projection, before the
            # softcap — as in `Cdna2MoE.forward`, the upstream `_moe_reference`
            # and `_situ_reference_kernel`. The first gfx90a T2 run
            # (2026-11-29) failed ~70% of elements because this reference
            # sigmoided the already-capped value.
            sigmoid = torch.sigmoid(g)
            g = 4.0 * torch.tanh(g / 4.0)
            u = 25.0 * torch.tanh(u / 25.0)
            activated = ((g * sigmoid) * u) * gamma[token, slot]
            activated = activated.bfloat16()[None]
            act, activated_row_max = activation_reference(activated, nv)
            down = act[0].double() @ weight("w2", expert).T
            if nv:
                assert torch.isfinite(activated_row_max).all()
                assert (activated_row_max > 0).all()
                down = apply_nvfp4_outer_scale(
                    down,
                    activated_row_max[0],
                    moe.experts.w2_weight_amax[expert],
                    moe.experts.w2_weight_outer_scale_denominator,
                )
            down = down.bfloat16().double()
            ref[token] += down
    ref = ref.bfloat16()
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), ref.float(), atol=2e-2, rtol=2e-2)

pytestmark=pytest.mark.architecture
