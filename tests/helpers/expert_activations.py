"""Count rounded Mini expert operands on development prompts. No timing or serving."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from cdna2.io import read, save, sha
from cdna2.models import MINI, ROOT, models
from cdna2.numerics import visits
from scripts.dspark_pair import require
from scripts.dspark_trajectories import Greedy, PackedCPU
from scripts.mi210.native import inputs
from scripts.mini_cpu_target import load_target


def observe(stats, values, nv):
    """Classify raw words, including subnormals, without FP comparisons."""
    require(values.dtype == (torch.float16 if nv else torch.bfloat16), "Wrong matrix operand dtype")
    normal, infinity = (1024, 0x7c00) if nv else (128, 0x7f80)
    bits = values.view(torch.int16) & 0x7fff
    require(bits.numel() and int(bits.max()) < infinity, "Invalid activation")
    smallest = int(bits.masked_fill(bits == 0, infinity).min())
    if smallest < infinity:
        stats["min_nonzero_bits"] = min(stats.get("min_nonzero_bits", infinity), smallest)
    for key, amount in (("calls", 1), ("words", bits.numel()), ("zero", int((bits == 0).sum())),
                        ("subnormal", int(((bits > 0) & (bits < normal)).sum()))):
        stats[key] = stats.get(key, 0) + amount


@torch.inference_mode()
def run(args):
    native = inputs(args.native, ROOT / "configs/dspark-workloads.json")
    dev = {k: v["input_ids"] for k, v in native.items() if not v["held_out"]}
    target = args.target / "trajectories.json"
    archive = read(target)
    cfg = archive["config"]
    require(set(dev) == set(archive["cases"]) and cfg["inputs_sha256"] == sha(args.native)
            and cfg["accelerator"] == sha(args.library), "Unpaired development evidence")
    schedule = visits(models()[MINI]["config"]["text_config"])
    stats = {}
    engine = PackedCPU(args.library, cfg["threads"])

    def collect(tensors, name, ids, values, maximum, repetitions):
        index = len(calls)
        nv = maximum is not None
        require(index < 2 * len(schedule) and nv == (schedule[index//2][0] < 20)
                and (name, repetitions, values.shape) == (
                    ("w13_weight", 8, (count*8, 2304)) if index % 2 == 0 else
                    ("w2_weight", 1, (count*8, 1152))), "Unexpected expert projection")
        calls.append(name)
        key = f"{phase}/{'nvfp4' if nv else 'mxfp8'}/{name}"
        # hf_reference expands each W13 token into eight identical slot inputs.
        observe(stats.setdefault(key, {}), values[::repetitions], nv)
        return engine(tensors, name, ids, values, maximum, repetitions)

    try:
        model, banks, source = load_target(args.checkpoint, collect, cfg["threads"])
        require(source["transformers_source"] == cfg["target_source"], "Target source drift")
        decoder = Greedy(model)
        for key, prompt in sorted(dev.items()):
            path = args.target / (key + ".safetensors")
            require(sha(path) == archive["cases"][key]["features_sha256"], "Changed development archive")
            saved = load_file(path)["ids"].tolist()
            cache = None
            # Replay a prompt, an ordinary token and a teacher-forced eight-row call.
            for phase, tokens in (("prompt", prompt), ("one", saved[:1]), ("eight", saved[1:9])):
                count, calls = len(tokens), []
                require(len(saved) >= 9, "Insufficient continuation")
                _, sampled, cache = decoder.forward(tokens, cache)
                require(len(calls) == 96, "Incomplete Mini call")
                if phase != "eight":
                    require(sampled[-1] == saved[int(phase == "one")], "Matched-split target drift")
            print(key, "checked", flush=True)
    finally:
        engine.pool.shutdown()
    return dict(cpu_only=True, source=source, library_sha256=cfg["accelerator"], stats=stats,
                trajectories_sha256=sha(target), script_sha256=sha(__file__), cases=len(dev))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "native", "target", "library", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    save(args.output, run(args))
