"""Runtime identity and validation shared by staging, the controller and workers."""

import os
import re
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import digest, read, sha


def runtime():
    return validate_lock(read(DATA / "runtime.lock.json"))


def validate_lock(lock):
    if (
        lock["schema_version"] != 3
        or not re.fullmatch(r"\d+\.\d+\.\d+", lock["vllm"])
        or not re.fullmatch(r"\d+\.\d+", lock["rocm"])
        or not re.fullmatch(r"[0-9a-f]{40}", lock["vllm_commit"])
        or not re.fullmatch(r"[0-9a-f]{64}", lock["vllm_python_sha256"])
    ):
        raise ValueError("Invalid runtime lock")
    for name in ("stock_image", "legacy_base"):
        if not re.fullmatch(r"docker.io/vllm/vllm@sha256:[0-9a-f]{64}", lock[name]):
            raise ValueError(f"Missing immutable {name} digest")
    return lock


def source_dir(staging=Path("staging")):
    """Default source checkout for offline probes. Explicit CLI paths take precedence."""
    return staging / f"vllm-{runtime()['vllm']}"


def rocm_build():
    """Exact wheel identity required by the Nano device launcher."""
    lock = runtime()
    return f"{lock['vllm']}+rocm{lock['rocm'].replace('.', '')}"


def check_version():
    installed = version("vllm")
    expected = runtime()["vllm"]
    if installed.split("+")[0] != expected:
        raise RuntimeError(
            f"Expected vLLM {expected}, found {installed}. Review the plugin before upgrading."
        )
    return installed


class Profile(NamedTuple):
    tuned: bool
    fusion: str | None

    @property
    def warps(self):
        return 2 if self.tuned else 4

    @property
    def projection(self):
        return "lut-32x128+lut-32x64" if self.tuned else "grouped"


def profile():
    name = os.getenv("VLLM_CDNA2_PROFILE", "default")
    fusion = os.getenv("VLLM_CDNA2_FUSION")
    if name not in ("default", "untuned"):
        raise ValueError("VLLM_CDNA2_PROFILE must be default or untuned")
    if fusion is not None and (name != "default" or fusion not in ("A", "B", "activation")):
        raise ValueError("Fusion requires the default profile and A, B or activation")
    return Profile(name == "default", fusion)


@cache
def linear_plan():
    return read(DATA / "mini-mi210-linear.json")


def linear_settings():
    return _linear_settings(profile().tuned)


@cache
def _linear_settings(tuned: bool):
    if not tuned:
        return {}
    return {(streams, n, k): (bn, warps, split) for streams, n, k, bn, warps, split in linear_plan()}


def backend_source(name):
    return (DATA.parent / "models/inkling2/backend" / name).read_text(encoding="utf8")


def plugin_site(config=None):
    return DATA.parent


def site_hash(site=None):
    root = DATA.parent
    files = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.suffix in (".py", ".json")}
    return digest(files)


def verified_site(site):
    if Path(site).resolve() != DATA.parent:
        raise ValueError("Use the installed vllm_cdna2 package")
    return site_hash()


def build_identity():
    tuning = profile()
    identity = dict(
        build_sha256=site_hash(),
        mini_fusion=tuning.fusion,
        mini_expert_warps=tuning.warps,
        mini_projection=tuning.projection,
    )
    if tuning.tuned:
        identity.update(mini_linear=linear_plan(), mini_decode_waves=3)
    return identity
