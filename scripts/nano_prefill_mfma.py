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


def multiply(x, weight, backend):
    """Expose the FP32 accumulator before the common BF16 rounding step."""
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
