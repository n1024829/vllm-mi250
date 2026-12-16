"""Opt-in, separate sensitivity run against the sealed verifier measurement function."""
import argparse
from pathlib import Path
from unittest.mock import patch

from cdna2 import verifier_device as device
from cdna2.bench import build_identity
from cdna2.components import gpu
from cdna2.io import append, save, sha
from cdna2.models import MINI, checkpoint_check, checkpoint_identity, models
from cdna2.runtime import check_version
from cdna2.verifier import SEED, kernels, routes
from scripts.mini_sensitivity import representative


def measure(torch, ns, bank, tokens, pattern, nv, fixture):
    # The sealed measurement owns correctness, graph capture and all timing.
    # Override only this fixture in the isolated process. Changed routes still
    # come from the original generator, including its explicit replay seed.
    def generate(width, key, seed=SEED):
        if (width, key, seed) == (tokens, pattern, SEED):
            return fixture
        return routes(width, key, seed)

    with patch.object(device, "routes", generate):
        return device.measure(torch, ns, bank, tokens, pattern, nv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    identity = checkpoint_identity(args.checkpoint)
    if any(args.output.iterdir()) or checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Expected an empty output directory and verified Mini checkpoint")
    from safetensors import safe_open
    import cdna2_inkling

    torch, devices = gpu()
    if len(devices) != 1:
        parser.error("Expose one gfx90a device")
    torch.manual_seed(SEED)
    site = Path(cdna2_inkling.__file__).resolve().parents[1]
    ns = kernels(site, args.output)
    save(args.output / "config.json", dict(seed=SEED, vllm=check_version(), **build_identity(),
         revision=models()[MINI]["revision"], devices=devices, fixture="real weights, synthetic routes and inputs",
         source=sha(args.output / "verifier_projections.py"), planner=sha(Path(device.__file__).with_name("verifier_ops.py"))))
    cases = 0
    path, = args.checkpoint.glob("model-*.safetensors")
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        for layer in (0, 20):
            bank = []
            for proj in ("w13", "w2"):
                key = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
                w, s = [weights.get_tensor(key + suffix).view(torch.uint8).cuda() for suffix in ("", "_scale")]
                k = 2304 if proj == "w13" else 1152
                if (tuple(w.shape) != (128, 2304, k // (2 if layer == 0 else 1))
                        or tuple(s.shape) != (128, 2304, k // (16 if layer == 0 else 32))
                        or any(t.data_ptr() % 16 or not t.is_contiguous() for t in (w, s))):
                    raise ValueError(f"Unexpected packed layout for {key}")
                amax = weights.get_tensor(key + "_amax").cuda() if layer == 0 else None
                den = weights.get_tensor(key + "_outer_scale_denominator").cuda() if layer == 0 else None
                bank.append((w, s, amax, den))
            for tokens in (8, 16):
                patterns = representative(tokens, "nvfp4" if layer == 0 else "mxfp8")
                for pattern, fixture in patterns:
                    result = measure(torch, ns, bank, tokens, pattern, layer == 0, fixture=fixture)
                    cases += 1
                    append(args.output / "components.jsonl", result)
                    print(layer, tokens, pattern, result["median_ms"], flush=True)
    if checkpoint_identity(args.checkpoint) != identity:
        raise ValueError("Mini snapshot changed during measurement")
    save(args.output / "complete.json", dict(cases=cases, checkpoint_verified=True,
         config=sha(args.output / "config.json"), data=sha(args.output / "components.jsonl")))


if __name__ == "__main__":
    main()
