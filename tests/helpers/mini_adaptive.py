"""M1.4 component experiment. Never selected by a serving profile."""

import sys
from types import SimpleNamespace
from unittest.mock import patch


def grouped_kernel():
    # In a CPU process vLLM can export a placeholder. Use the actual Triton
    # package for this isolated check without importing the vLLM platform.
    import triton
    import triton.language as tl

    with patch.dict(sys.modules, {"vllm.triton_utils": SimpleNamespace(triton=triton, tl=tl)}):
        from vllm_cdna2.models.inkling2.backend.ops.cdna2 import MINI_TILED_LOADER, _grouped_mm
    if MINI_TILED_LOADER != 3:
        raise RuntimeError("Expected the M1.4 tiled reader")
    return _grouped_mm


def widths(tokens, *, short, limit):
    """Use logical target positions before top-8 replication and padding."""
    if type(tokens) is not int or tokens < 1 or type(limit) is not int or limit < 1:
        raise ValueError("Expected positive target and threshold counts")
    if short not in ((16, 16), (16, 32), (32, 16), (32, 32)):
        raise ValueError("Expected two MFMA widths")
    return short if tokens <= limit else (32, 32)


def check_reader():
    import numpy as np
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    # Triton 3.8's NumPy dot multiplies raw uint16 BF16 words. Decode these
    # two operands only, leaving every load, address and cast under test.
    original = InterpreterBuilder.create_dot

    def dot(builder, a, b, d, *args, **kwargs):
        if a.data.dtype == b.data.dtype == np.uint16:

            def fp32(words):
                return (words.astype(np.uint32) << 16).view(np.float32)

            return TensorHandle(fp32(a.data) @ fp32(b.data) + d.data, d.dtype.scalar)
        return original(builder, a, b, d, *args, **kwargs)

    with patch.object(InterpreterBuilder, "create_dot", dot):
        _check_impulses()


def _check_impulses():
    import numpy as np
    import torch

    from tests.helpers.expert_layout import fingerprint, tile
    from vllm_cdna2.kernels.common.nvfp4.packed import Projection

    kernel = grouped_kernel()
    for fmt in ("nvfp4", "mxfp8"):
        nv = fmt == "nvfp4"
        for k, repeat in ((2304, 8), (1152, 1)):
            # Two physical tiles and two experts. Poison expert zero. Use
            # exact dyadic impulses so interpreter rounding cannot hide errors.
            p = Projection(fmt, 1, 64, k, repeat)
            x, w, s, expected = fingerprint(p)
            bank = torch.from_numpy(tile(p, w, s))
            bank = torch.cat((torch.zeros_like(bank), bank))
            x = torch.from_numpy(x).view(torch.float16 if nv else torch.bfloat16)
            source = torch.arange(4).repeat_interleave(repeat)
            rows = len(source)
            padded = max(16, rows)
            slots = torch.full((padded,), rows, dtype=torch.int32)
            slots[:rows] = torch.arange(rows, dtype=torch.int32).flip(0)
            owners = torch.ones(padded // 16, dtype=torch.int32)
            for bn in (32, 16, 32):
                out = torch.full((rows + 1, 64), -123, dtype=torch.bfloat16)
                kernel[(len(owners), 64 // bn)](
                    x,
                    bank,
                    bank,
                    torch.full((4,), 1536.0),
                    torch.ones(2),
                    torch.ones(1),
                    slots,
                    owners,
                    torch.tensor([padded], dtype=torch.int32),
                    out,
                    rows,
                    k,
                    64,
                    repeat,
                    nv,
                    16,
                    bn,
                    128 if nv else 64,
                    LOADER=3,
                    num_warps=2,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                assert torch.equal(
                    out[:-1].view(torch.int16), torch.from_numpy(expected.view(np.int16))[source]
                )
                assert (out[-1] == -123).all()


if __name__ == "__main__":
    import os

    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("Run with TRITON_INTERPRET=1 on CPU")
    check_reader()
