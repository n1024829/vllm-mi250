"""Extract a small private real-row fixture for the CPU vocabulary kernel rehearsal."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from cdna2 import mistral5_store as store
from cdna2.io import read, sha
from scripts.mi210.nano_full import CASES, require


@torch.inference_mode()
def build(source,root,out):
    summary = read(source/"summary.json")
    require(not torch.cuda.is_available() and not out.exists() and out.suffix == ".npz" and
            summary["stable_cpu"] and summary["cpu_only"] and
            sha(source/"hidden.safetensors") == summary["hidden_sha256"], "Invalid CPU fixture")
    states = load_file(str(source/"hidden.safetensors"))
    rows, ids, winners = [], set(), []
    for case,(_,prompt) in CASES.items():
        for row,score in zip(states[case][len(prompt)-1:],summary["cases"][case],strict=True):
            rows.append(row)
            ids.update(score["ids"])
            winners.append(score["ids"][0])
    ids.update([0,1,2,262143,4095,4096])
    for i in range(262144):
        if len(ids)%16 == 0:
            break
        ids.add(i)
    _,tensors,_ = store.load(root,"nano")
    ordered = sorted(ids)
    np.savez(out,x=torch.stack(rows).view(torch.uint16).numpy(),
             w=tensors["output.weight"][ordered].view(torch.uint16).numpy(),
             ids=ordered,winners=winners)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--root",type=Path,default=Path("staging/mistral5/nano"))
    build(**vars(cli.parse_args()))
