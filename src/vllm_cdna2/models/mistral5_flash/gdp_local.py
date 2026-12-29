"""Diagnose the five-head Flash convolution and readout on locked target samples."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5.mistral5_probe import load, sub
from vllm_cdna2.models.mistral5_flash import gdp_graph as gdp
from vllm_cdna2.models.mistral5_flash.gdp_tp8 import RANKS, worker


def dimensions(layer):
    if len(layer) != 17 or any(t.dtype != torch.bfloat16 for t in layer.values()):
        raise ValueError("Incomplete Flash layer zero")
    heads = gdp.HEADS // RANKS
    channels = sum(layer["attention.w" + p + ".weight"].size(0) for p in "qkv")
    if heads != 5 or channels != 3520 * RANKS:
        raise ValueError("Invalid local Flash layout")
    return heads, channels // RANKS


def run(args):
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected eight GCDs")
    info, lock = model.fixture("flash")
    cfg = info["config"]
    gdp.validate(cfg)
    layer = sub(load(args.root, lock), "layers.0.")
    dimensions(layer)
    layer = {k: v.clone() for k, v in layer.items()}
    samples = gdp.references(args.history, args.root, layer, cfg)
    args.output.mkdir()
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(worker, ((cfg, layer), samples, args.output, uri, True), nprocs=RANKS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--history", nargs=2, action="append", required=True)
    run(cli.parse_args())
