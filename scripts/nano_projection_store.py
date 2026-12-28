"""Isolated TP1 Nano experiment for the last store of an ordered one-row projection."""


def project(x, weight):
    """Use the original GEMV tree and specialize its output pointer to BF16."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    if not (
        x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and len(x) == 1
        and x.shape[1] == weight.shape[1]
        and x.shape[1] in (768, 1536, 3072)
        and len(weight) > 0
        and weight.is_contiguous()
    ):
        raise ValueError("Expected one Nano projection row and a contiguous BF16 matrix")

    rows = len(weight)
    result = torch.empty((1, rows), device=x.device, dtype=torch.bfloat16)
    kernel = ordered_mv[((rows + 7) // 8, 1)](
        x.contiguous().view(torch.uint16),
        weight.view(torch.uint16),
        result,
        rows,
        x.shape[1],
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return result, kernel
