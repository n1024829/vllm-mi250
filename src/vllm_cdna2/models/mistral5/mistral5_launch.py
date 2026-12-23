"""Allocation-free Mistral 5 component launches for prepared, contiguous buffers.

The caller owns outputs, aligned route buffers and activation tables. Compile
or interpret the same kernels with scripts/mistral5_opt_check.py.
"""

from vllm_cdna2.models.mistral5 import mistral5 as m5
from vllm_cdna2.models.mistral5 import mistral5_ops as ops

OPTIONS = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)


def prepare(x, table, out, *, activate=False, mx=True):
    rows, k = x.size()
    if (
        k % 32
        or tuple(out.size()) != (rows, k)
        or (activate and tuple(table.size()) != (65536,))
        or not (mx or activate)
    ):
        raise ValueError("Expected complete MX groups and a BF16 activation table")
    ops.prepare_rows[(rows, (k + 255) // 256)](x, table, out, K=k, B=256, ACT=activate, MX=mx, **OPTIONS)


def project(x, w, s, ids, out, mode, *, repeat=1, routing=None):
    """Pass prevalidated MXLinear.variant for scaled matrices. W2 uses the
    same top-ten IDs as W1 and consumes one activation per slot.
    """
    r, n = out.size()
    k = x.size()[1]
    routed = mode == "packed"
    rows = r // 10 if routed else r
    experts = w.size()[0] if routed else 1
    prefix = (experts, n) if routed else (n,)
    if (
        repeat not in (1, 10)
        or tuple(x.size()) != (r // repeat, k)
        or tuple(w.size()) != (*prefix, k // 2 if routed else k)
        or (routed and (r != 10 * rows or repeat not in (1, 10) or tuple(ids.size()) != (rows, 10)))
        or (mode != "bf16" and tuple(s.size()) != (*prefix, k // 32))
    ):
        raise ValueError("Mismatched projection operands")
    params = m5.schedule(n, k, mode, rows, experts=experts, repeat=repeat)
    grid_n = (n + params["BN"] - 1) // params["BN"]
    if "BM" not in params:
        ops.gemv[(r, grid_n)](x, w, s, ids, out, **params, **OPTIONS)
        return
    bm = params["BM"]
    if routed:
        if routing is None:
            raise ValueError("Prefill requires grouped routing")
        slots, owners, end = routing
        blocks = owners.size()[0]
        if tuple(slots.size()) != (blocks * bm,) or tuple(end.size()) != (1,):
            raise ValueError("Mismatched routing allocation")
        if not blocks:
            return
    else:
        slots = owners = end = ids
        blocks = (r + bm - 1) // bm
    ops.prefill[(blocks, grid_n)](x, w, s, slots, owners, end, out, r, **params, **OPTIONS)


def linear(x, weight, scales, out, mode, *, scratch=None, activation=None, projector=None):
    """Dense projection. For shared W2 pass the table built with routed=False.

    Use a validated MXLinear's byte buffers and variant together. BF16
    projections use the original matrix and a dummy byte buffer for scales.
    """
    if mode not in ("bf16", "trunc_signed", "lookup"):
        raise ValueError("Expected a dense projection")
    if mode != "bf16" or activation is not None:
        if scratch is None:
            raise ValueError("Missing activation scratch")
        prepare(
            x,
            activation if activation is not None else x,
            scratch,
            activate=activation is not None,
            mx=mode != "bf16",
        )
        x = scratch
    (projector or project)(x, weight, scales, scales, out, mode)


def expert_width(weight):
    """Logical output width of a row-major or group-major packed expert bank."""
    return weight.size(1) * weight.size(3) if weight.ndim == 5 else weight.size(1)


def expert_block(x, ids, gains, up, down, table, scratch, out, *, routing=None, projector=None):
    """Four reusable BF16 buffers. For padded prefill, initialize y1 to
    zero before first use and set inactive gains to zero on every replay.
    """
    rows, latent = x.size()
    a, y1, hidden, y2 = scratch
    if (
        tuple(gains.size()) != (rows, 10)
        or tuple(out.size()) != (rows, latent)
        or tuple(y2.size()) != (rows * 10, latent)
        or tuple(y1.size()) != (rows * 10, expert_width(up[0]))
        or (projector is None and (up[0].ndim != 3 or down[0].ndim != 3))
        or up[0].size()[0] != down[0].size()[0]
    ):
        raise ValueError("Incompatible expert bank or route shapes")
    prepare(x, table, a)
    run = projector or project
    run(a, *up, ids, y1, "packed", repeat=10, routing=routing)
    prepare(y1, table, hidden, activate=True)
    run(hidden, *down, ids, y2, "packed", routing=routing)
    ops.combine[(rows, (latent + 255) // 256)](y2, gains, out, H=latent, B=256, **OPTIONS)


def recurrent(q, k, v, beta, decay, initial, states, out):
    """Post-convolution GDP. Beta is sigmoid-transformed and decay is log decay."""
    width, heads, d = q.size()
    if (
        width not in (1, 2, 4)
        or d != 128
        or tuple(k.size()) != (width, heads, 3, d)
        or tuple(v.size()) != (width, heads, 3, 64)
        or tuple(beta.size()) != (width, heads, 3)
        or tuple(decay.size()) != (width, heads)
        or tuple(initial.size()) != (heads, 64, d)
        or tuple(states.size()) != (width, heads, 64, d)
        or tuple(out.size()) != (width, heads, 64)
    ):
        raise ValueError("Mismatched GDP buffers")
    ops.delta[(heads, 8)](
        q, k, v, beta, decay, initial, states, out, HEADS=heads, WIDTH=width, D=d, DV=64, B=8, **OPTIONS
    )
