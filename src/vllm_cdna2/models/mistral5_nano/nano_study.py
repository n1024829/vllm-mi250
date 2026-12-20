from importlib.metadata import version

ROCM_TRITON = ("3.8.0", "3.8.0+git669b31ac.rocm10.1.0")


def check_triton():
    """Pin the stock ROCm distribution separately from the offline compiler."""
    import triton

    pair = triton.__version__, version("triton")
    if pair != ROCM_TRITON:
        raise ValueError(f"Unexpected ROCm Triton build {pair}")
    return dict(triton=pair[0], triton_distribution=pair[1])
