"""Interpreter/CPU exact parity for the stacked GDP projection wrapper."""

import torch

from vllm_cdna2.models.mistral5_nano import ordered_stack
from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv


def ordered_mv_reference(x, w):
    """CPU emulation of ordered_mv.ordered_mv before the final BF16 store."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError("Expected BF16")
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or w.shape[1] % 8:
        raise ValueError("Unsupported reference shape")
    tokens, k = x.shape
    rows = w.shape[0]
    acc = torch.zeros((tokens, rows, 8), dtype=torch.float32)
    xf, wf = x.float(), w.float()
    for start in range(0, k, 8):
        acc = acc + wf[None, :, start : start + 8] * xf[:, None, start : start + 8]
    s0 = acc[..., 0] + acc[..., 4]
    s1 = acc[..., 1] + acc[..., 5]
    s2 = acc[..., 2] + acc[..., 6]
    s3 = acc[..., 3] + acc[..., 7]
    return (s0 + s1) + (s2 + s3)


def exact_gpu_interpreter():
    gen = torch.Generator().manual_seed(2583)
    opts = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    # Direct kernel check for output-row boundaries 1 and 512 and 512 input rows.
    for tokens, rows, k in [(1, 1, 16), (1, 512, 16), (3, 512, 8), (512, 8, 8)]:
        x = torch.randn((tokens, k), generator=gen).bfloat16()
        w = torch.randn((rows, k), generator=gen).bfloat16()
        expected = ordered_mv_reference(x, w)
        out = torch.full((tokens, rows), float("nan"), dtype=torch.float32)
        ordered_mv[((rows + 7) // 8, tokens)](
            x.view(torch.uint16), w.view(torch.uint16), out, rows, k, **opts
        )
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))


def exact_stack_slicing():
    gen = torch.Generator().manual_seed(2584)
    sizes = ordered_stack.SIZES
    rows = ordered_stack.ROWS
    # Full row offsets and slice casts at K=16 for both input-row sizes.
    for tokens in (1, 512):
        x = torch.randn((tokens, 16), generator=gen).bfloat16()
        parts = [torch.randn((size, 16), generator=gen).bfloat16() for size in sizes]
        outputs = [ordered_mv_reference(x, part).bfloat16() for part in parts]
        stacked = torch.cat(outputs, dim=1)
        assert stacked.shape == (tokens, rows)
        sliced = ordered_stack.slice_output(stacked)
        for actual, expected in zip(sliced, outputs, strict=True):
            assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            assert torch.equal(actual[:, :1], expected[:, :1])
            assert torch.equal(actual[:, -1:], expected[:, -1:])
        del outputs, parts, x, stacked, sliced


def exact_production_layer():
    prefix = "layers.0.attention."
    values = {}
    # Use zeros plus sparse boundary lanes to keep the CPU test light while
    # covering every output-row offset at the production K=3072 shape.
    for name, size in zip(
        ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"), ordered_stack.SIZES, strict=True
    ):
        weight = torch.zeros((size, 3072), dtype=torch.bfloat16)
        weight[0, :8] = torch.tensor([1, -1, 0.5, 0.25, 1e-4, -1e-4, 3, -2]).bfloat16()
        weight[-1, -8:] = torch.tensor([2**-8, -(2**-8), 1, -1, 0.75, -0.5, 2, -3]).bfloat16()
        weight[min(size - 1, 7), 100] = 1.5
        values[prefix + name + ".weight"] = weight
    stacked = ordered_stack.layer_weight(values, prefix)
    assert stacked.shape == (ordered_stack.ROWS, 3072) and stacked.dtype == torch.bfloat16
    x = torch.zeros((1, 3072), dtype=torch.bfloat16)
    x[0, :8] = torch.tensor([1, 2, -1, 0.5, -0.25, 3, 2**-8, -(2**-8)]).bfloat16()
    x[0, 100] = -0.5
    x[0, -8:] = torch.tensor([1, 1, 0, -0.5, 0.25, 2**-8, 1, -1]).bfloat16()
    separate = [
        ordered_mv_reference(x, values[prefix + name + ".weight"]).bfloat16()
        for name, _ in ordered_stack.PARTS
    ]

    def reference(x_row, weight):
        return ordered_mv_reference(x_row, weight).bfloat16()

    sliced = ordered_stack.project(x, stacked, project_fn=reference)
    for got, want in zip(sliced, separate, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


torch.set_num_threads(1)
exact_gpu_interpreter()
exact_stack_slicing()
exact_production_layer()
