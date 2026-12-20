"""Runtime identity and validation shared by staging, the controller and workers."""
import re
from importlib.metadata import version
from pathlib import Path

from .io import digest, read, sha
from .models import DATA, ROOT


def runtime():
    return validate_lock(read(DATA / "runtime.lock.json"))


def validate_lock(lock):
    if (lock["schema_version"] != 3 or not re.fullmatch(r"\d+\.\d+\.\d+", lock["vllm"])
            or not re.fullmatch(r"\d+\.\d+", lock["rocm"])
            or not re.fullmatch(r"[0-9a-f]{40}", lock["vllm_commit"])
            or not re.fullmatch(r"[0-9a-f]{64}", lock["vllm_python_sha256"])):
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
        raise RuntimeError(f"Expected vLLM {expected}, found {installed}. Review the plugin before upgrading.")
    return installed


def site_hash(site):
    site = Path(site)
    if not (site / "cdna2_inkling/loop.py").is_file():
        raise ValueError("Missing CDNA 2 plugin. Run python -m cdna2.stage first.")
    files = {}
    for path in site.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in plugin site: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(site).as_posix()] = sha(path)
    return digest(files)


def plugin_site(config):
    return Path(config.get("plugin_directory") or ROOT / "staging/plugin/site").resolve()


def verified_site(site):
    """Bind the mounted site and its wheel to the reviewed local build record."""
    manifest = read(site.parent / "build.json")
    fingerprint = site_hash(site)
    if manifest["runtime"] != runtime() or manifest["site_hash"] != fingerprint:
        raise ValueError("Staged site or runtime differs from the plugin build manifest")
    name = manifest["wheel"]
    if not re.fullmatch(r"mi210_campaign-[a-zA-Z0-9_.+-]+-py3-none-any\.whl", name):
        raise ValueError("Unexpected staged wheel name")
    wheel = site.parent / name
    if wheel.is_symlink() or sha(wheel) != manifest["wheel_sha256"]:
        raise ValueError("Plugin wheel SHA-256 mismatch")
    return fingerprint
