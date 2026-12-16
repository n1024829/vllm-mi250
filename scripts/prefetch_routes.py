"""Capture private Mini CPU routes on locked development prefixes and two long chunk fixtures."""
import argparse
from itertools import chain, cycle, islice
from pathlib import Path

import torch
from safetensors.torch import load_file

from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, models
from cdna2.numerics import visits
from scripts.dspark_pair import require
from scripts.dspark_trajectories import PackedCPU
from scripts.mi210.native import inputs
from scripts.mini_cpu_target import load_target


@torch.inference_mode()
def capture(args):
    native = inputs(args.native, ROOT / "configs/dspark-workloads.json")
    dev = {name:item["input_ids"] for name,item in native.items() if not item["held_out"]}
    manifest = args.target / "trajectories.json"
    meta = read(manifest)
    require(set(dev) == set(meta["cases"]) and sha(args.native) == meta["config"]["inputs_sha256"]
            and sha(args.library) == meta["config"]["accelerator"], "Unexpected capture inputs")
    project = PackedCPU(args.library, args.threads)
    model, banks, source = load_target(args.checkpoint, project, args.threads)
    require(source["transformers_source"] == meta["config"]["target_source"], "Different model code")
    layers = model.model.language_model.layers
    schedule = visits(models()[MINI]["config"]["text_config"])
    observed = []

    def collect(module, args, result):
        layer, _ = schedule[len(observed)]
        ids = result[2]
        require(module is layers[layer].mlp.gate and ids.shape == (len(tokens), 8)
                and int(ids.min()) >= 0 and int(ids.max()) < 128
                and (ids.sort(-1).values.diff(dim=-1) > 0).all(), "Invalid route capture")
        observed.append(ids.to(torch.uint8).tolist())

    for layer in layers:
        layer.mlp.gate.register_forward_hook(collect)
    sequences = {}
    for name, prompt in sorted(dev.items()):
        path = args.target / (name+".safetensors")
        row = meta["cases"][name]
        require(sha(path) == row["features_sha256"] and len(prompt) == row["input_length"], "Changed trajectory")
        ids = load_file(path)["ids"].tolist()
        require(len(ids) == row["tokens"], "Wrong length")
        sequences[name] = (len(prompt), prompt+ids[:-1])
    # A deterministic stress fixture, kept out of all predictor training.
    for n in (256, 512):
        sequences["chunk"+str(n)] = (n, list(islice(cycle(chain.from_iterable(dev[k] for k in sorted(dev))), n)))
    config = dict(source=source, inputs=sha(args.native), manifest=sha(manifest), dll=sha(args.library),
                  script=sha(__file__), cpu_only=True, schedule=[list(pair) for pair in schedule])
    data = read(args.output) if args.output.exists() else dict(config=config, cases={})
    require(data["config"] == config and data["cases"].keys() <= sequences.keys(), "Different resume source")
    for name, (n, tokens) in sequences.items():
        if name in data["cases"]:
            continue
        print("Start", name, len(tokens), flush=True)
        observed.clear()
        result = model.model.language_model(input_ids=torch.tensor([tokens]), use_cache=False)
        require(len(observed) == 48 and result.last_hidden_state.isfinite().all(), "Incomplete forward")
        data["cases"][name] = dict(prompt=n, tokens=len(tokens), routes=observed.copy())
        save(args.output, data)
        print("Captured", name, len(tokens), flush=True)
    project.pool.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("native","checkpoint","target","library","output"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=5)
    capture(cli.parse_args())
