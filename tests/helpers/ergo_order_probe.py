import torch

from vllm_cdna2.models.ergo.tiny_ergo_exact import BF


def witnesses():
    # Place three exactly representable nonzero terms at distinct offsets.
    # A single unit survives iff +2**26 and -2**26 cancel before it is added.
    # For positive squares, two ones survive iff they combine before 2**24.
    a, b = torch.where(~torch.eye(127, dtype=torch.bool))
    x = torch.zeros((len(a), 128), dtype=BF)
    y = torch.zeros_like(x)
    rows = torch.arange(len(a))
    x[:, 0] = 2**26
    x[rows, a + 1] = -(2**26)
    x[rows, b + 1] = 1
    y[:, 0] = 1
    y[rows, a + 1] = 1
    y[rows, b + 1] = 4096
    return x, y
