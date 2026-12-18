"""Plan, run or check the isolated 4K Mini experiment with a single publisher snapshot."""
import argparse
import json
import subprocess
from pathlib import Path

from cdna2 import dspark, mini_kv_dspark as joint, serve
from cdna2.io import read
from cdna2.models import checkpoint_check
from cdna2.precision import expert_formats
from scripts import mini_dspark_bench as bench


def plan(builds, checkpoint, sampler):
    # Ordinary Mini deliberately ignores mtp.safetensors. Verify both identities.
    lock = dspark.verify_draft(checkpoint)
    if missing := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(f"Invalid Mini snapshot: {missing}")
    settings = bench.plan(builds, "bf16", sampler, 4096)
    settings["argv"] = serve.mini_dspark_command(sampler, 4096, bundled=True)
    settings["argv"] += ["--generation-config", "vllm", "--override-generation-config",
                         json.dumps(dict(temperature=1.0, top_p=1.0, top_k=-1))]
    settings["env"].update(VLLM_SERVER_DEV_MODE="0", CDNA2_MINI_SNAPSHOT="1",
                           ROCR_VISIBLE_DEVICES="0")
    settings["snapshot"] = dict(lock=lock, loaders=dict(root="/model", target=dspark.TARGET_WEIGHT,
                                                      draft=dspark.WEIGHT))
    return settings


def docker_command(settings, checkpoint, evidence):
    """No host ports or checkout mount. Use docker exec for private loopback tests."""
    args = ["docker", "run", "--rm", "--init", "--pull", "never", "--network", "none",
            "--name", "mini-dspark-4k", "--shm-size", "8g", "--device", "/dev/kfd",
            "--device", "/dev/dri"]
    for root, dst in ((checkpoint, "/model"), (Path(settings["site"]), "/opt/cdna2"),
                      (evidence, "/results")):
        if any(c in str(root) for c in ',"\n\r'):
            raise ValueError("Invalid bind mount path")
        if dst != "/results" and (root.is_relative_to(evidence) or evidence.is_relative_to(root)):
            raise ValueError("Keep writable evidence separate from read-only inputs")
        mount = f"type=bind,src={root},dst={dst}"
        args += ["--mount", mount if dst == "/results" else mount + ",readonly"]
    for key, value in settings["env"].items():
        args += ["-e", f"{key}={value}"]
    exe, *argv = settings["argv"]
    return args + ["--entrypoint", exe, settings["image"], *argv]


def check(settings, checkpoint, evidence):
    formats = expert_formats(read(checkpoint / "hf_quant_config.json"), 24)
    bench.check(evidence, settings, formats)
    if read(evidence / "snapshot.json") != settings["snapshot"]:
        raise ValueError("Different Mini draft or loader selection")
    execution = read(evidence / "draft-execution.json")
    if execution != dict(speculator="MiniDSparkSpeculator", modes=["decode-graph"], width=8):
        raise ValueError("Expected single-client draft graph replay")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--sampler", choices=joint.SAMPLERS, default="greedy")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Start the isolated container in the foreground")
    mode.add_argument("--check", action="store_true", help="Check receipts after a single-client probe")
    args = cli.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    evidence = args.evidence.resolve()
    settings = plan(args.builds.resolve(strict=True), checkpoint, args.sampler)
    command = docker_command(settings, checkpoint, evidence)
    if args.check:
        check(settings, checkpoint, evidence)
        print("Mini worker, loader settings, caches, packed dispatch and C1 draft replay verified")
    elif args.run:
        bench.initialize(evidence, settings)
        subprocess.run(command, check=True)
    else:
        print(json.dumps(dict(settings=settings, command=command), indent=2))


if __name__ == "__main__":
    main()
