"""Isolate the impact of the interpreter's sensitive dots on the two saved CPU outputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cdna2 import ergo_layer, ergo_slice
from cdna2.io import read, save, sha


def replace(eager, higher, rows):
    result = eager.clone()
    missing = {tuple(i) for i in (eager != higher).nonzero().tolist()}
    for row in rows:
        index = row["row"], row["column"]
        if (index not in missing or eager[index].item() != row["eager"] or higher[index].item() != row["fp64"]):
            raise ValueError("Inconsistent or duplicate sensitive coordinate")
        missing.remove(index)
        result[index] = row["actual"]
        if not result[index].isfinite() or result[index].item() != row["actual"]:
            raise ValueError("Expected a finite BF16 result")
    if missing:
        raise ValueError("Incomplete sensitivity report")
    return result


@torch.inference_mode()
def run(weights, cpu, replay, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    report, summary = read(cpu / "report.json"), read(replay)
    if (output.exists() or report["exact"] is not True or summary["cpu_report"] != sha(cpu / "report.json")
            or report["reference_sha256"] != sha(cpu / "reference.npz") or report["lock_sha256"] != sha(ergo_slice.LOCK)):
        raise ValueError("Use matching verified inputs and a fresh output")
    w, experts = ergo_layer.load(weights)
    with np.load(cpu / "reference.npz", allow_pickle=False) as archive:
        def stage(key):
            data = np.concatenate([archive[name + "." + key] for name in ("sparse", "tail")])
            t = torch.from_numpy(data)
            return t.view(torch.bfloat16) if t.dtype == torch.uint16 else t

        local, gain = stage("local"), stage("gamma")
        if not torch.equal(torch.tensor(experts)[local], stage("ids")):
            raise ValueError("Changed expert order")
        expected = {key: stage(key) for key in ("norm", "routed", "shared_activation", "shared_down", "shared", "mlp")}
        down, up = stage("down"), stage("shared_up")
        changes = summary["sensitive"]
        other = replace(up, stage("fp64_shared_up"), changes.get("shared_up", []))
        arms = {"control": down}
        for arm in ("direct", "lookup", "matvec"):
            arms[arm] = replace(down, stage("fp64_down"), changes["down"].get(arm, []))
    matrix = w["shared_down_proj"].T.contiguous().T
    results = {}
    for name, values in arms.items():
        norm = ergo_layer.rms(values, w["expert_output_norm.scale"][local.flatten()])
        routed = (norm.reshape(2, 8, -1) * gain[..., None]).sum(1).bfloat16()
        for shared_name, shared_up in (("original", up), ("substituted", other)):
            activation = shared_up.relu().square()
            # Match the one-input CPU dispatch rather than switching to a two-row GEMM.
            branch = torch.cat([row @ matrix for row in activation.split(1)])
            shared = ergo_layer.rms(branch, w["shared_expert_output_norm.scale"])
            actual = dict(norm=norm, routed=routed, shared_activation=activation, shared_down=branch,
                          shared=shared, mlp=routed + shared)
            checks = ergo_layer.compare(expected, actual)
            results[name + "-" + shared_name] = checks
            print(name, shared_name, {k: v["different"] for k, v in checks.items()})
    if any(c["different"] for c in results["control-original"].values()):
        raise ValueError("Unmodified CPU control differs from eager")
    save(output, dict(device_execution=False, full_kernel_replay=False, cpu=summary["cpu_report"],
                      interpreter=sha(replay), script=sha(__file__), cases=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "cpu", "replay", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
