"""Plan matched 4K comparisons. This module cannot run or qualify a device."""

import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from zipfile import ZipFile

from vllm_cdna2.io import read, sha
from vllm_cdna2.models.mistral5_nano.performance import flags
from vllm_cdna2.models.mistral5_nano.run_4k import verify

PREFIX = "VLLM_CDNA2_NANO_"
KERNELS = {"conv": "CONV_SILU", "rms": "GATED_RMS", "wave": "WAVE64_DECODE", "softmax": "ORDERED_SOFTMAX"}
FAMILIES = ("control", "fixed", "adaptive", "writer", "c1", "c4-wide", "c4-narrow", *KERNELS, "stack", "mtp")


@dataclass(frozen=True)
class Arm:
    users: int = 1
    mode: str = "combined"
    family: str = "control"

    def settings(self):
        if type(self.users) is not int or self.users not in (1, 2, 4) or self.family not in FAMILIES:
            raise ValueError("Unsupported concurrency or candidate")
        if self.mode not in ("eager", "graph", "prefill", "combined"):
            raise ValueError("Unknown graph/prefill setting")
        c4 = self.users == 4
        graph = self.mode in ("combined", "graph")
        env = {"4K": "1", **{k.removeprefix(PREFIX): v for k, v in flags(self.mode).items()}}
        name = self.family
        if name in ("fixed", "adaptive"):
            if self.users != 1 or self.mode != "combined":
                raise ValueError("Layout comparison requires the isolated C1 combined workload")
            env.update(PETIT_W1="32", PETIT_W2="32")
            if name == "adaptive":
                env["SINGLE"] = "32/8"
        elif name in ("c1", "c4-wide", "c4-narrow"):
            if self.mode != "combined" or self.users != (1 if name == "c1" else 4):
                raise ValueError("Wrong finalist width or mode")
            env["FINALIST"] = name
        elif name in (*KERNELS, "stack"):
            if self.users != 1 or self.mode != "combined":
                raise ValueError("Kernel comparisons require the C1 combined control")
            for component in ("conv", "rms", "wave") if name == "stack" else (name,):
                env[KERNELS[component]] = "1"
        elif name == "writer":
            if self.users == 2 or self.mode not in ("prefill", "combined"):
                raise ValueError("Keep the ordered prefill control fixed for C1/C4 writers")
            env["FUSION"] = "c4=b128w2" if c4 else "c1=b64w1"
            if graph:
                env["GRAPH_WRITER"] = "1"
        elif name == "mtp" and (self.users != 1 or self.mode != "eager"):
            raise ValueError("Depth one requires isolated eager C1")
        if c4:
            env["C4"] = "1"
            if not graph and name != "writer":
                env["C4_REFERENCE"] = "1"
        return dict(
            slots=4 if c4 else 2,
            depth=int(name == "mtp"),
            environment={PREFIX + k: v for k, v in env.items()},
        )

    def check(self, observed):
        expected = self.settings()["environment"]
        neutral = {
            "INDEX": "scalar",
            "FUSION": "off",
            "FINALIST": "off",
            "C4": "0",
            "C4_REFERENCE": "0",
            "GRAPH_WRITER": "0",
            "EXPERT_TILE": "16",
            "EXPERT_REUSE": "0",
        }
        extras = {PREFIX + k: v for k, v in neutral.items()}
        actual = {
            k: v
            for k, v in observed.items()
            if k.startswith(PREFIX) and (k in expected or extras.get(k) != v)
        }
        if actual != expected:
            raise ValueError("Stale, missing or extra Nano setting")


def compare(candidate, wheel, manifest):
    """Require one unambiguous treatment, one build, one fixture and fresh arm starts."""
    config = candidate.settings()
    if candidate.family == "control" and candidate.mode == "eager":
        raise ValueError("Identical arms")
    control = replace(
        candidate, family="control", mode="eager" if candidate.family == "control" else candidate.mode
    )
    if not re.fullmatch("[0-9a-f]{64}", manifest):
        raise ValueError("Expected sealed manifest digest")
    # Reject an incompatible checkout early. This cannot attest to runtime dispatch.
    with ZipFile(wheel) as package:
        prefix = "vllm_cdna2/models/mistral5_nano/"
        names = set(package.namelist())
        for mod in ("integration", "layout", "candidate"):
            if prefix + mod + ".py" not in names:
                raise ValueError("Missing target sources")
        sources = b"\n".join(package.read(prefix + m + ".py") for m in ("integration", "layout", "candidate"))
        if candidate.family.startswith(("c1", "c4-")):
            if prefix + "finalist_model.py" not in names:
                raise ValueError("Missing finalist implementation")
            sources += package.read(prefix + "finalist_model.py")
        if candidate.family == "writer" and prefix + "fusion.py" not in names:
            raise ValueError("Missing writer implementation")
        if candidate.family == "mtp" and b"class CDNA2NanoMTP(" not in sources:
            raise ValueError("Missing speculative support")
        switches = set(re.findall(rb"\bVLLM_CDNA2_NANO_[A-Z0-9_]+\b", sources))
        for arm in (control.settings(), config):
            for key in arm["environment"]:
                if key.encode() not in switches and not (
                    key.endswith(("_W1", "_W2")) and b"VLLM_CDNA2_NANO_PETIT_{part}" in sources
                ):
                    raise ValueError(f"Wheel lacks {key}")
    gates = ["two clean passes", "IDs, stops, scores, routes and isolation", "dispatch and rollback"]
    if candidate.family == "stack":
        gates.extend(["qualify-conv", "qualify-rms", "qualify-wave"])
    if candidate.users == 4:
        gates.extend(["M2.29 capacity and slot safety", "M2.19 unfused control"])
    if candidate.family == "writer":
        gates.append("M2.18 BF16 writer screen")
    if candidate.family == "mtp":
        gates.append("M2.2 native rollback")
    return dict(
        qualified=False,
        wheel=sha(wheel),
        manifest=manifest,
        tp=1,
        max_model_len=4096,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        users=candidate.users,
        candidate=asdict(candidate),
        arms=dict(A=control.settings(), B=config),
        orders=[["A", "B"], ["B", "A"]],
        prerequisites=gates,
        expert_defaults=dict(tile=16, reuse=False),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("manifest")
    p.add_argument("family", choices=FAMILIES)
    p.add_argument("--mode", default="combined")
    p.add_argument("--users", type=int, default=1)
    args = p.parse_args()
    verify(args.kit, args.manifest)
    wheel = args.kit / read(args.kit / "manifest.json")["wheel"]
    print(json.dumps(compare(Arm(args.users, args.mode, args.family), wheel, args.manifest), indent=2))


if __name__ == "__main__":
    main()
