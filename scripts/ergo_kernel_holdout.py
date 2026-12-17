"""Fresh end-to-end Ergo CPU comparison on inputs outside the six original cases."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cdna2 import ergo_full as full
from cdna2.io import save, sha
from scripts import ergo_cpu_order as ordered, ergo_kernel_model as wave
from scripts.fusion_reference import bf, unpack


def inputs():
    x = torch.randn(7, 8192, generator=torch.Generator().manual_seed(88173)).bfloat16()
    x[0] = 0
    x[1] *= .03125
    x[2] *= 4
    x[3] = -x[4]
    x[5, 1::2] = 0
    x[6, :16] *= 64
    return x


def project(x, w, ids, routed, shared):
    def dots(a, key):
        raw, s = w[key], w[key + "_scale"]
        return np.stack([routed(t, raw[e], s[e]) for t, e in zip(a, ids, strict=True)])

    up = dots(np.repeat(x, 8, 0), "up_proj")
    act = wave.relu2(up)
    down = dots(unpack(act), "down_proj")
    other = shared(x, w["shared_up_proj"])
    hidden = wave.relu2(other)
    branch = shared(unpack(hidden), w["shared_down_proj"])
    return dict(up=up, activation=act, down=down, shared_up=other, shared_activation=hidden, shared_down=branch,
                norm=ordered.norm(down, w["expert_output_norm.scale"][ids]),
                shared=ordered.norm(branch, w["shared_expert_output_norm.scale"]))


@torch.inference_mode()
def run(directory, output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    weights, _ = full.load(directory)
    w = wave.weights(directory)
    x = inputs()
    expected = full.snapshot(x, full.eager.observe(full.eager.build(weights), x))
    route = full.route(x, weights)
    for key, value in route.items():
        np.testing.assert_array_equal(value.numpy(), expected[key])
    ids = route["ids"].numpy().ravel()
    gain = route["gamma"].numpy()[..., None]
    checks = {}
    for name, routed, shared in (("ordered", ordered.routed, ordered.shared), ("wave", wave.expert, wave.shared)):
        values = project(x.float().numpy(), w, ids, routed, shared)
        terms = unpack(values["norm"]).reshape(len(x), 8, -1) * gain
        values["routed"] = bf(ordered.serial(terms, 1))
        values["mlp"] = bf(unpack(values["routed"]) + unpack(values["shared"]))
        checks[name] = {k: wave.difference(v, expected[k]) for k, v in values.items()}
        print(name, {k: v["bit_different"] for k, v in checks[name].items()}, flush=True)
    save(output, dict(inputs=len(x), seed=88173, device="cpu", experts=len(set(ids)),
                      file=full.ergo_shard.SHA256, cases=checks, source=sha(__file__), torch=torch.__version__,
                      numpy=np.__version__, ordered=sha(ordered.__file__), wave=sha(wave.__file__)))
    if any(stage["bit_different"] for stage in checks["ordered"].values()):
        raise ValueError("Review the desktop arithmetic on the independent inputs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output")
    run(args.directory, args.output)
