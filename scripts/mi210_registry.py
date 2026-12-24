"""One cold registry inspection per process. Never load weights or start an engine."""

import argparse
import os
import re
from tempfile import TemporaryDirectory


def check_assignment(env):
    if not (
        re.fullmatch(r"[1-9][0-9]*", env.get("SLURM_JOB_ID", ""))
        and env.get("SLURM_JOB_PARTITION") == "MI210"
        and env.get("SLURM_JOB_NUM_NODES") == "1"
        and env.get("SLURM_GPUS_ON_NODE") == "1"
        and re.fullmatch(r"[0-9]+", env.get("SLURM_JOB_GPUS", ""))
    ):
        raise RuntimeError("Expected one allocated MI210")
    # Require an unambiguous physical ordinal. Never construct or remap a mask.
    if env.get("ROCR_VISIBLE_DEVICES") != env["SLURM_JOB_GPUS"]:
        raise RuntimeError("Allocation and ROCr mask differ")
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if key in env and env[key] != "0":
            raise RuntimeError("Ambiguous secondary visibility mask")


def check_device(torch):
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible ROCm device")
    props = torch.cuda.get_device_properties(0)
    if not re.search(r"\bMI210\b", props.name) or props.gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("Expected MI210 gfx90a")
    if torch.cuda.mem_get_info(0)[0] < 8 * 2**30:
        raise RuntimeError("Insufficient free memory")
    torch.cuda.set_per_process_memory_fraction(0.0625, 0)


def check_entry(registry, target, arm):
    entry = registry.models[target]
    if entry.class_name != target:
        raise RuntimeError("Unexpected registry entry")
    if arm == "register":
        return
    if arm != "inspect" or entry.inspect_model_cls().architecture != target:
        raise RuntimeError("Unexpected inspected architecture")


def inspect(model, arm):
    from vllm_cdna2.runtime import check_version

    check_version()
    from vllm_cdna2.plugin import register

    register()
    from vllm import ModelRegistry

    if model == "nano":
        from vllm_cdna2.models.mistral5_nano.layout import TARGET

        target = TARGET
    else:
        target = "Inkling2LoopForConditionalGeneration"
    check_entry(ModelRegistry, target, arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("nano", "mini"))
    parser.add_argument("arm", choices=("register", "inspect"))
    args = parser.parse_args()
    check_assignment(os.environ)
    with TemporaryDirectory() as cache:
        os.environ.update(
            VLLM_CACHE_ROOT=cache,
            VLLM_PLUGINS="vllm_cdna2",
            VLLM_CDNA2_ENABLE="1",
            VLLM_CDNA2_NANO="1" if args.model == "nano" else "0",
            VLLM_CDNA2_PROFILE="default",
            VLLM_ROCM_USE_AITER="0",
            VLLM_USE_RUST_FRONTEND="0",
            VLLM_NO_USAGE_STATS="1",
            HF_HUB_OFFLINE="1",
        )
        import torch

        check_device(torch)
        print("MI210 registry starting", args.model, args.arm, flush=True)
        inspect(args.model, args.arm)
        print("MI210 registry completed", args.model, args.arm, flush=True)


if __name__ == "__main__":
    main()
