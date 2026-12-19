"""Exercise Nano pages from the unpacked offline kit. Default to CPU."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from cdna2.io import sha
from cdna2_nano import layout, sparse

ROOT = Path(__file__).resolve().parent


def runtime():
    if (os.environ.get("VLLM_PLUGINS") != "cdna2_nano" or os.environ.get("CDNA2_NANO") != "1"
            or not torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a"):
        raise RuntimeError("Require the isolated Nano plugin and a gfx90a ROCm device")
    from vllm import ModelRegistry
    from vllm.plugins import load_general_plugins
    from vllm.transformers_utils.config import get_config
    from vllm.v1.worker.gpu.spec_decode.speculator_config import registered_speculative_methods
    load_general_plugins()
    from cdna2_nano.integration import draft_config
    if (not {layout.TARGET, layout.DRAFT} <= ModelRegistry.get_supported_archs()
            or "cdna2_nano_mtp" not in registered_speculative_methods()):
        raise ValueError("Nano plugin missing from vLLM")
    for override, cls in [(None, layout.TARGET), (draft_config, layout.DRAFT)]:
        cfg = get_config(str(ROOT/"config"), False, config_format="hf", hf_overrides_fn=override)
        if cfg.architectures != [cls]:
            raise ValueError(f"Wrong architecture for {cls}")
    from cdna2.runtime import check_version
    return check_version()


def check(draft, device):
    path = ROOT/("draft.npz" if draft else "target.npz")
    with np.load(path, allow_pickle=False) as f:
        def words(name):
            return torch.from_numpy(f[name]).view(torch.bfloat16).to(device)

        q, kv, iq, key, weights = [words(k) for k in ("q", "kv", "iq", "key", "weights")]
        ref = torch.from_numpy(f["cache"])
        expected, ids = words("expected").cpu(), torch.from_numpy(f["ids"])
    # Two non-contiguous pages, a null block and a neighbouring layer canary.
    p = 1280
    raw = torch.full((3, 2, 1, p, sparse.page_bytes(draft)), 203, dtype=torch.uint8, device=device)
    raw[2, 0, 0].copy_(ref[0])
    raw[1, 0, 0].copy_(ref[1])
    cache = sparse.Paged(raw[:, 0], draft)
    batch = sparse.Batch(torch.tensor([[2, 1]], dtype=torch.int32, device=device),
                         torch.tensor([2053], device=device), torch.tensor([0], dtype=torch.int32, device=device),
                         torch.tensor([2054], dtype=torch.int32, device=device), 2054)
    cache.write(batch, -key, -kv)
    if torch.equal(cache.cache[1].cpu(), ref[1]):
        raise ValueError("Rejection did not change the cache")
    actual, selected = cache.forward(batch, q, kv, iq[None], key, weights[None])
    torch.testing.assert_close(cache.cache.cpu()[[2, 1]], ref, rtol=0, atol=0)
    if (raw[0] != 203).any() or (raw[:, 1] != 203).any():
        raise ValueError("Write outside layer or into null page")
    selected = selected.cpu()
    torch.testing.assert_close(selected.sort().values, ids.sort().values, rtol=0, atol=0)
    actual = actual.cpu()
    tol = {"atol": 2.e-5, "rtol": .009} if device == "cuda" else {"atol": 0, "rtol": 0}
    torch.testing.assert_close(actual, expected, **tol)
    return dict(cache="draft" if draft else "target", fixture=sha(path), selected=selected.numel(),
                index=cache.index_mode if device == "cuda" else "cpu",
                reordered=int((selected != ids).sum()), max_error=float((actual.float()-expected.float()).abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm", action="store_true", help="Also check real vLLM registration and use gfx90a")
    args = parser.parse_args()
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha(ROOT/name) != digest:
            raise ValueError(f"Changed probe file {name}")
    if not __debug__ or os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("Enable assertions and turn off Triton interpretation")
    torch.set_num_threads(2)
    with torch.inference_mode():
        version = runtime() if args.rocm else None
        results = [check(draft, "cuda" if args.rocm else "cpu") for draft in (False, True)]
    print(json.dumps(dict(device_execution=args.rocm, vllm=version, torch=torch.__version__, results=results)))
