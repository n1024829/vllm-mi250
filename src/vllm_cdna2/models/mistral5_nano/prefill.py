"""Ordered Nano TP1 prefill kernels. Imported only by the opt-in candidate."""

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS, normalize


@triton.jit
def _chunk(M, Q, K, V, Beta, Decay, Y, Final, T, RELOAD: tl.constexpr = False):
    if RELOAD:
        tl.static_assert(T == 1, "Key reload requires a single decode token")
    # One wave per head. Each lane owns one independent 128-word memory
    # row across the entire chunk. Only the final state goes back to HBM.
    h = tl.program_id(0)
    v = tl.arange(0, 64)
    row = (h * 64 + v) * 128
    memory = ()
    for c in tl.static_range(128):
        memory += (tl.load(M + row + c),)
    for t in range(T):
        i = t * 24 + h
        factor = tl.load(Decay + i)
        decayed = ()
        for c in tl.static_range(128):
            decayed += (memory[c] * factor,)
        memory = decayed
        for j in range(3):
            k = i * 3 + j
            dot = tl.full((64,), 0.0, tl.float32)
            for c in tl.static_range(128):
                dot = tl.fma(memory[c], tl.load(K + k * 128 + c), dot)
            err = tl.load(V + k * 64 + v).to(tl.float32) - dot
            step = tl.load(Beta + k) * err
            updated = ()
            for c in tl.static_range(128):
                # The 24 decode heads each use three keys, so k is already in [0, 71].
                # Keep a distinct address expression for the first five groups even
                # when the HIP JIT specialises K for 32-bit buffer offsets.
                key = K + tl.minimum(k, 71) * 128 if RELOAD and c < 80 else K + k * 128
                updated += (memory[c] + step * tl.load(key + c),)
            memory = updated
        read = tl.full((64,), 0.0, tl.float32)
        for c in tl.static_range(128):
            read = tl.fma(memory[c], tl.load(Q + i * 128 + c), read)
        divisor = tl.full((64,), 128.0**0.5, tl.float32)
        scaled = (read.to(tl.float64) / divisor.to(tl.float64)).to(tl.float32)
        tl.store(Y + i * 64 + v, scaled.to(tl.bfloat16))
    for c in tl.static_range(128):
        tl.store(Final + row + c, memory[c])


def recurrent_chunk(state, q, k, v, beta, decay):
    n = len(q)
    if (
        not 16 < n <= 512
        or state.shape != (24, 64, 128)
        or state.dtype != torch.float32
        or q.shape != (n, 3072)
        or k.shape != (n, 9216)
        or v.shape != (n, 4608)
        or beta.shape != (n, 24, 3)
        or decay.shape != (n, 24)
    ):
        raise ValueError("Expected one ordered TP1 prefill chunk")
    y = q.new_empty((n, 24, 64))
    final = torch.empty_like(state, memory_format=torch.contiguous_format)
    _chunk[(24,)](
        state.contiguous(),
        normalize(q),
        normalize(k),
        v.contiguous(),
        beta.contiguous(),
        decay.contiguous(),
        y,
        final,
        n,
        **OPTS,
    )
    return y, final
