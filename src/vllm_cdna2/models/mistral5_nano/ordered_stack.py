"""Opt-in stacked GDP projections for single-row graph decode.

Six independent BF16 projections at the same reduction order are concatenated
along the output-row axis and evaluated with one ordered_mv launch. Every row
still follows the identical eight-lane FP32 reduction and FP32->BF16 cast.
"""

PARTS = (
    ("wq", 3072),
    ("wk", 9216),
    ("wv", 4608),
    ("w_beta", 72),
    ("w_decay", 24),
    ("wo_gate", 1536),
)
SIZES = tuple(size for _, size in PARTS)
ROWS = sum(SIZES)
HIDDEN = 3072
PER_LAYER_BYTES = ROWS * HIDDEN * 2


def concat_rows(tensors):
    import torch

    if len(tensors) != len(PARTS):
        raise ValueError("Expected six GDP projection weights")
    for index, (tensor, (_, rows)) in enumerate(zip(tensors, PARTS, strict=True)):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 2
            or tensor.shape != (rows, HIDDEN)
            or tensor.dtype != torch.bfloat16
        ):
            raise ValueError(f"Unexpected stacked GDP weight: {PARTS[index][0]}")
    if len({t.device for t in tensors}) != 1:
        raise ValueError("Stacked GDP weights must share a device")
    stacked = torch.cat([tensor.contiguous() for tensor in tensors], dim=0)
    if stacked.shape != (ROWS, HIDDEN) or stacked.dtype != torch.bfloat16 or not stacked.is_contiguous():
        raise ValueError("Incomplete stacked GDP weight")
    return stacked


def layer_weight(values, prefix):
    return concat_rows([values[prefix + name + ".weight"] for name, _ in PARTS])


def prepare(values, *, prefixes=None):
    if prefixes is None:
        from vllm_cdna2.models.mistral5_nano.layout import layers

        prefixes = [f"layers.{index}.attention." for index, kind, _ in layers() if kind == "M"]
    prefixes = list(prefixes)
    if len(set(prefixes)) != len(prefixes) or not prefixes:
        raise ValueError("Invalid stacked GDP layer list")
    stacks = {prefix: layer_weight(values, prefix) for prefix in prefixes}
    info = {
        "layers": len(stacks),
        "rows": ROWS,
        "per_layer_bytes": PER_LAYER_BYTES,
        "total_bytes": PER_LAYER_BYTES * len(stacks),
    }
    device = stacks[prefixes[0]].device
    if device.type == "cuda":
        import torch

        info["peak_bytes"] = int(torch.cuda.max_memory_allocated(device))
    else:
        info["peak_bytes"] = None
    return stacks, info


def slice_output(out):
    import torch

    if (
        not isinstance(out, torch.Tensor)
        or out.ndim != 2
        or out.shape[1] != ROWS
        or out.dtype != torch.bfloat16
    ):
        raise ValueError("Expected concatenated BF16 GDP projection rows")
    parts = out.split(SIZES, dim=1)
    q, k, v, beta, decay, gate = parts
    # Small one-row slices are contiguous but make the contract explicit for
    # kernels that require contiguous logits.
    return (
        q,
        k,
        v,
        beta.contiguous(),
        decay.contiguous(),
        gate.contiguous(),
    )


def project(x, weight, *, project_fn=None):
    if not isinstance(weight, object) or getattr(weight, "shape", None) != (ROWS, HIDDEN):
        raise ValueError("Unexpected stacked GDP weight shape")
    if project_fn is None:
        from vllm_cdna2.models.mistral5_nano.ordered_mv import project as project_fn

    out = project_fn(x, weight)
    if out.shape != (len(x), ROWS):
        raise ValueError("Unexpected stacked GDP projection shape")
    return slice_output(out)
