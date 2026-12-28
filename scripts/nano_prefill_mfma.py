"""Diagnostic 9,216 by 3,072 GDP key projection. No model or serving dispatch."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.nano_full import require

OPTIONS = dict(num_warps=4, num_stages=2)
WIDTH = 3072
OUTPUT = 9216


@triton.jit
def _project(X, W, Y, T, N: tl.constexpr, K: tl.constexpr):
    # Weights are already contiguous [N, K]. Use a view in registers.
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.full((64, 64), 0.0, tl.float32)
    for i in range(K // 32):
        k = i * 32 + tl.arange(0, 32)
        a = tl.load(X + m[:, None] * K + k[None, :], mask=m[:, None] < T, other=0.0)
        b = tl.load(W + n[:, None] * K + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float32)
    tl.store(Y + m[:, None] * N + n[None, :], acc, mask=m[:, None] < T)


def _operands(x, weight):
    require(
        x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.ndim == 2
        and 16 < len(x) <= 512
        and x.shape[1] == WIDTH
        and weight.shape == (OUTPUT, WIDTH),
        "Expected contiguous Nano GDP prefill operands",
    )


def multiply(x, weight, backend):
    """Expose the FP32 accumulator before the common BF16 rounding step."""
    _operands(x, weight)
    if backend == "blas":
        # The launcher must check the actual library trace before naming a backend.
        return torch.mm(x, weight.T, out_dtype=torch.float32), None
    require(backend == "triton", "Unsupported matrix path")
    out = torch.empty((len(x), OUTPUT), dtype=torch.float32, device=x.device)
    compiled = _project[(triton.cdiv(len(x), 64), OUTPUT // 64)](
        x, weight, out, len(x), OUTPUT, WIDTH, **OPTIONS
    )
    return out, compiled


def compare(x, weight, ordered, trial, *, exact):
    """Check all dots in FP64 for the bounded synthetic screen only."""
    require(
        ordered.shape == trial.shape == (len(x), len(weight))
        and ordered.dtype == trial.dtype == torch.float32
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and 0 < x.shape[1] == weight.shape[1] <= WIDTH,
        "Invalid projection capture",
    )
    a, b = x.double(), weight.double()
    reference = a @ b.T
    # Synthetic operands have no underflow or overflow. A BF16 product fits
    # FP32 exactly. Bound even a serial accumulation by gamma_K * sum |x*w|.
    ku = x.shape[1] * 2**-24
    bound = (ku / (1 - ku)) * (a.abs() @ b.abs().T)
    require(torch.isfinite(bound).all() and torch.isfinite(reference).all(), "Nonfinite input")
    errors = []
    for result in (ordered, trial):
        gap = (result.double() - reference).abs()
        require(torch.isfinite(result).all() and (gap <= bound).all(), "Unexplained projection error")
        if exact:
            require(not gap.any(), "Integer projection mismatch")
        errors.append(float(gap.max()))
    left, right = ordered.bfloat16(), trial.bfloat16()
    disagreed = left != right
    rounded = reference.float().bfloat16()
    locations = disagreed.nonzero()
    first = locations[0].tolist() if len(locations) else None
    return dict(
        max_fp64_errors=errors,
        changed_fp32=int((ordered != trial).sum()),
        changed_bf16=len(locations),
        first=first,
        ordered_matches=int((disagreed & (left == rounded)).sum()),
        trial_matches=int((disagreed & (right == rounded)).sum()),
        neither=int((disagreed & (left != rounded) & (right != rounded)).sum()),
    )


@triton.jit
def _screen(X, W, Y, Flag, T, N: tl.constexpr, K: tl.constexpr):
    # Empirical filter only. A clear flag is not an accuracy certificate.
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    z = tl.full((64, 64), 0.0, tl.float32)
    mass = tl.full((64, 64), 0.0, tl.float32)
    for i in range(K // 32):
        k = i * 32 + tl.arange(0, 32)
        a = tl.load(X + m[:, None] * K + k[None, :], mask=m[:, None] < T, other=0.0)
        b = tl.load(W + n[:, None] * K + k[None, :])
        z = tl.dot(a, tl.trans(b), z, out_dtype=tl.float32)
        ax = tl.abs(a.to(tl.float32)).to(tl.bfloat16)
        bw = tl.abs(b.to(tl.float32)).to(tl.bfloat16)
        mass = tl.dot(ax, tl.trans(bw), mass, out_dtype=tl.float32)
    radius = tl.maximum(mass / 2097152.0, tl.abs(z) / 32768.0)
    lower = (z - radius).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    upper = (z + radius).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    index = m[:, None] * N + n[None, :]
    tl.store(Y + index, z, mask=m[:, None] < T)
    tl.store(Flag + index, (lower != upper).to(tl.uint8), mask=m[:, None] < T)


@triton.jit
def _repair(X, W, Y, Positions, Size, Total, N: tl.constexpr, K: tl.constexpr):
    # One wave per eight potentially unrelated dots. Preserve the lane
    # mapping and final reduction of ordered_mv even for the partial wave.
    pos = tl.program_id(0) * 8 + tl.arange(0, 8)
    flat = tl.load(Positions + pos, pos < Size, other=0)
    valid = (pos < Size) & (flat >= 0) & (flat < Total)
    dst = tl.where(valid, flat, 0).to(tl.int32)
    row = dst // N
    col = dst % N
    lane = tl.arange(0, 8)
    acc = tl.full((8, 8), 0.0, tl.float32)
    for i in range(K // 8):
        k = i * 8 + lane
        a = tl.load(X + row[:, None] * K + k[None, :])
        w = tl.load(W + col[:, None] * K + k[None, :])
        af = (a.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        wf = (w.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        acc = acc + wf * af
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (8, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (8, 2, 2)))
    p, q = tl.split(one + two)
    tl.store(Y + dst, p + q, valid)


def screen(x, weight):
    """Select uncertain words. Include the device-to-host size synchronization in timing."""
    _operands(x, weight)
    y = torch.empty((len(x), OUTPUT), device=x.device, dtype=torch.float32)
    flags = torch.empty_like(y, dtype=torch.uint8)
    kernel = _screen[(triton.cdiv(len(x), 64), OUTPUT // 64)](
        x, weight, y, flags, len(x), OUTPUT, WIDTH, **OPTIONS
    )
    positions = flags.flatten().nonzero().flatten()
    return y, positions, kernel


def repair(x, weight, y, positions):
    """In-place FP32 correction of indices returned by screen, before the final BF16 cast."""
    _operands(x, weight)
    require(
        y.shape == (len(x), OUTPUT)
        and y.dtype == torch.float32
        and y.is_contiguous()
        and positions.ndim == 1
        and positions.dtype == torch.int64
        and positions.is_contiguous()
        and y.device == positions.device == x.device
        and len(positions) <= y.numel(),
        "Invalid repair storage",
    )
    if not len(positions):
        return None
    return _repair[(triton.cdiv(len(positions), 8),)](
        x.view(torch.uint16),
        weight.view(torch.uint16),
        y,
        positions,
        len(positions),
        y.numel(),
        OUTPUT,
        WIDTH,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
