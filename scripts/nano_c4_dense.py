"""Private four-row decode experiment using the ordered Nano matrix kernels."""

from functools import cache
from types import MappingProxyType

from vllm_cdna2.models.mistral5_nano import layout
from vllm_cdna2.models.mistral5_nano.nano_full import require


@cache
def matrices():
    """Unscaled BF16 linear calls for one ordered target body, excluding the router."""
    keys = []
    for layer, kind, routed in layout.layers():
        prefix = f"layers.{layer}."
        if kind == "M":
            for name in ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate", "wo"):
                keys.append(prefix + "attention." + name)
        elif kind == "*":
            for name in ("wk", "weights_proj"):
                keys.append(prefix + "attention.indexer." + name)
        if routed:
            keys.extend((prefix + "routed_expert_down_proj", prefix + "routed_expert_up_proj"))
    schema = dict(layout.schema())
    result = {}
    for key in keys:
        dtype, shape, _ = schema[key + ".weight"]
        require(
            dtype == "BF16" and len(shape) == 2 and key + ".qscale_weight" not in schema,
            "Expected an unscaled matrix",
        )
        result[key] = shape
    require(len(result) == len(keys) == 296, "Unexpected projection inventory")
    return MappingProxyType(result)


def launch_shape(rows, shape, *, tiled):
    """Match the original one-wave launch. Only the token grid varies."""
    require(type(rows) is int and rows == 4 and type(tiled) is bool, "Expected four decode rows")
    require(shape in matrices().values(), "Unexpected projection shape")
    outputs, _ = shape
    tile = 4 if tiled and outputs >= 128 else 1
    return ((outputs + 7) // 8, rows // tile), tile


def project(x, weight, *, tiled):
    """Return rounded output and compiled kernel for dispatch and spill checks."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv, ordered_mv_tiled

    grid, tile = launch_shape(len(x), tuple(weight.shape), tiled=tiled)
    require(
        x.is_cuda
        and x.device == weight.device
        and x.shape == (4, weight.shape[1])
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous(),
        "Expected four BF16 rows and the original contiguous weight",
    )
    out = torch.empty((4, len(weight)), dtype=torch.float32, device=x.device)
    args = (x.contiguous().view(torch.uint16), weight.view(torch.uint16), out, len(weight))
    options = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    if tile == 4:
        kernel = ordered_mv_tiled[grid](*args, 4, weight.shape[1], tile, **options)
    else:
        kernel = ordered_mv[grid](*args, weight.shape[1], **options)
    return out.to(torch.bfloat16), kernel
