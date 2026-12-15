"""Export Tiny Ergo RMS inputs plus seeded positive FP32 controls for the interpreter."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cdna2.io import save, sha
from cdna2.tiny_ergo_replay import reference


def run(directory, out):
    torch.set_num_threads(2)
    refs = reference(directory)
    saved = torch.cat([x.float().square().mean(-1).flatten() + 1e-12 for name, x in sorted(refs.items())
                       if name.endswith((".down", ".shared_down"))])
    control = torch.exp(torch.randn(128000, generator=torch.Generator().manual_seed(868)) * 3)
    rows = {}
    for name, x in (("saved", saved), ("control", control)):
        actual = x.rsqrt()
        split = x.double().sqrt().float().reciprocal()
        if not torch.equal(split, actual) or not split.isfinite().all():
            raise ValueError(f"Review observed eager rsqrt on {name}")
        rows[name] = dict(count=x.numel(), split_differences=int((split != actual).sum()),
                          single_round_differences=int((actual != x.double().rsqrt().float()).sum()),
                          torch_sqrt_reciprocal_differences=int((actual != x.sqrt().reciprocal()).sum()))
    inputs = torch.cat([saved, control])
    out.mkdir(parents=True)
    np.savez(out / "roots.npz", x=inputs.numpy(), expected=inputs.rsqrt().numpy())
    save(out / "roots.json", dict(device="cpu", torch=torch.__version__, groups=rows, source=sha(__file__),
                                  reference_sha256=sha(directory / "reference.safetensors"),
                                  arrays=sha(out / "roots.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.directory, args.out)
