"""Identify CPU reduction order from synthetic cancellations without any checkpoint inputs."""
import argparse
from pathlib import Path

import torch

from cdna2.io import save, sha
from cdna2.tiny_ergo_exact import BF, rms_sum, routed_sum, shared_sum


def witnesses():
    # Place three exactly representable nonzero terms at distinct offsets.
    # A single unit survives iff +2**26 and -2**26 cancel before it is added.
    # For positive squares, two ones survive iff they combine before 2**24.
    a, b = torch.where(~torch.eye(127, dtype=torch.bool))
    x = torch.zeros((len(a), 128), dtype=BF)
    y = torch.zeros_like(x)
    rows = torch.arange(len(a))
    x[:, 0] = 2**26
    x[rows, a+1] = -(2**26)
    x[rows, b+1] = 1
    y[:, 0] = 1
    y[rows, a+1] = 1
    y[rows, b+1] = 4096
    return x, y


@torch.inference_mode()
def run(output):
    torch.set_num_threads(2)
    x, y = witnesses()
    w = torch.ones(128, 128, dtype=BF)
    shared = (x @ w.T)[:, 0]
    routed = (x @ w)[:, 0]
    squares = y.float().square()
    measured = dict(shared=shared, routed=routed, rms=squares.mean(-1)*128)
    reducers = dict(shared=shared_sum, routed=routed_sum, rms=rms_sum)
    checks = {}
    for key, observed in measured.items():
        inputs = squares if key == "rms" else x.float()
        differences = {name: int((func(inputs) != observed).sum()) for name, func in reducers.items()}
        checks[key] = dict(vectors=len(x), mismatches=differences,
                           matching_tree_only=all((v == 0) == (k == key) for k, v in differences.items()))
    result = dict(device="cpu", torch=torch.__version__, threads=torch.get_num_threads(),
                  capability=torch.backends.cpu.get_cpu_capability(), source_sha256=sha(__file__),
                  synthetic=True, checks=checks)
    save(output, result)
    print(result)
    if not all(row["matching_tree_only"] for row in checks.values()):
        raise ValueError("CPU dispatch changed or the synthetic controls no longer distinguish the trees")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output")
    run(args.output)
