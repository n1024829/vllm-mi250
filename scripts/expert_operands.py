"""Derive the MI210 component's full decoded operand hashes from the Mini CPU checkpoint."""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from cdna2.io import save
from cdna2.models import MINI, checkpoint_check, checkpoint_identity, models
from cdna2.reference import e2m1, e4m3fn, e8m0
from scripts import expert_candidates as candidate, expert_device, expert_trial


@lru_cache(maxsize=2)
def lookup(fmt):
    """Evaluate each allowed value/scale pair once using the independent scalar decoders."""
    lo, hi = candidate.LIMITS[fmt]
    if fmt == "nvfp4":
        q = np.array([[e2m1(b & 15), e2m1(b >> 4)] for b in range(256)])
        scales = np.array([e4m3fn(i) for i in range(lo, hi + 1)])
        values = q[None, :, :] * scales[:, None, None]
        halves = values.astype("<f2")
        np.testing.assert_array_equal(halves.astype(np.float64), values)
        return halves.view("<u4").reshape(-1, 256)
    # NaN codes are rejected at bank admission before indexing this table.
    q = np.array([e4m3fn(b) if (b & 127) != 127 else 0.0 for b in range(256)])
    scales = np.array([e8m0(i) for i in range(lo, hi + 1)])
    values = q[None, :] * scales[:, None]
    rounded = values.astype("<f4")
    np.testing.assert_array_equal(rounded.astype(np.float64), values)
    bits = rounded.view("<u4")
    if np.any(bits & 0xffff):
        raise ValueError("Inexact BF16 product")
    return (bits >> 16).astype("<u2")


def fingerprint(fmt, raw, scales):
    if not candidate.eligible(fmt, raw, scales):
        raise ValueError("Out-of-domain weight bank")
    lo = candidate.LIMITS[fmt][0]
    table = lookup(fmt)
    group = 8 if fmt == "nvfp4" else 32
    codes = raw.reshape(-1, group)
    groups = scales.reshape(-1)
    # Bounded chunks, in the exact order consumed by the device comparison.
    step = (1 << 22) // group
    digest = sha256()
    for start in range(0, len(groups), step):
        chunk = slice(start, start + step)
        decoded = table[groups[chunk, None] - lo, codes[chunk]]
        digest.update(decoded)
    return digest.hexdigest()


def run(checkpoint):
    import torch
    from safetensors import safe_open

    identity = checkpoint_identity(checkpoint)
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(errors)
    shard, = [f for f in models()[MINI]["files"] if f["name"].startswith("model-")
              and f["name"].endswith(".safetensors")]
    banks = {}
    with safe_open(str(checkpoint / shard["name"]), framework="pt", device="cpu") as weights:
        for fmt, layers in expert_trial.LAYERS.items():
            for layer in layers:
                for repeat in (8, 1):
                    raw, scales, *_ = expert_device.host_bank(torch, weights, fmt, layer, repeat)
                    key = f"{layer}/{repeat}"
                    banks[key] = fingerprint(fmt, raw.numpy(), scales.numpy())
                    print(fmt, key, banks[key], flush=True)
    if checkpoint_identity(checkpoint) != identity:
        raise ValueError("Changed checkpoint during operand audit")
    return dict(checkpoint_sha256=shard["sha256"], decoded_sha256=banks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    save(args.output, run(args.checkpoint))
