#!/usr/bin/env python3
"""Verify installed Mooncake Store, Transfer Engine, master and HIP linkage."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE = "mooncake-transfer-engine-rocm"
HIP_LIBRARIES = ("libamdhip64.so.7", "libhsa-runtime64.so.1")


def load_lock(path):
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        lock.get("schema_version") != 1
        or lock.get("package") != PACKAGE
        or not re.fullmatch(r"\d+\.\d+\.\d+", str(lock.get("version")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(lock.get("sha256")))
    ):
        raise ValueError("Invalid Mooncake lock")
    return lock


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_ldd(path, required=()):
    result = subprocess.run(["ldd", str(path)], capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    if result.returncode != 0 or "not found" in output:
        raise RuntimeError(f"Unresolved shared library for {Path(path).name}: {output.strip()}")
    resolved = {}
    for line in output.splitlines():
        match = re.match(r"^\s*(\S+)\s+=>\s+(\S+)", line)
        if match and match.group(2) != "not found":
            resolved[match.group(1)] = match.group(2)
    for library in required:
        if library not in resolved or not Path(resolved[library]).is_file():
            raise RuntimeError(f"{Path(path).name} does not resolve {library}")
    return resolved


def hip_runtime_version(engine_linkage):
    hip = ctypes.CDLL(engine_linkage["libamdhip64.so.7"])
    query = hip.hipRuntimeGetVersion
    query.argtypes = [ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    version = ctypes.c_int()
    status = query(ctypes.byref(version))
    if status != 0 or version.value <= 0:
        raise RuntimeError(f"hipRuntimeGetVersion failed: status={status}, version={version.value}")
    return version.value


def check_master(package_root):
    binary = package_root / "mooncake_master"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError("Missing executable mooncake_master package binary")
    script = shutil.which("mooncake_master")
    if not script:
        raise RuntimeError("Missing mooncake_master console script")
    result = subprocess.run([script, "--help"], capture_output=True, text=True, timeout=30, check=False)
    output = result.stdout + result.stderr
    if result.returncode not in (0, 1) or "Flags from" not in output:
        raise RuntimeError(f"mooncake_master --help failed: rc={result.returncode}, output={output[:200]!r}")
    return result.returncode, binary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lock",
        nargs="?",
        type=Path,
        default=Path("/opt/cdna2/mooncake.lock.json"),
        help="Mooncake lock JSON",
    )
    args = parser.parse_args(argv)
    lock = load_lock(args.lock)
    installed = importlib.metadata.version(PACKAGE)
    if installed != lock["version"]:
        raise RuntimeError(f"Expected Mooncake {lock['version']}, installed {installed}")

    import mooncake
    import mooncake.engine
    import mooncake.store

    if mooncake.engine.SUPPORT_HIP is not True:
        raise RuntimeError("Mooncake engine was not built with HIP support")
    if mooncake.engine.SUPPORT_CUDA is not False:
        raise RuntimeError("Mooncake ROCm wheel unexpectedly enables CUDA")
    engine = mooncake.engine.TransferEngine()
    store = mooncake.store.MooncakeDistributedStore()
    if engine is None or store is None:
        raise RuntimeError("Failed to construct Mooncake TransferEngine or Store")

    package_root = Path(mooncake.__file__).resolve().parent
    engine_so = Path(mooncake.engine.__file__).resolve()
    store_modules = sorted(package_root.glob("_store*.so"))
    if len(store_modules) != 1:
        raise RuntimeError(f"Expected one Mooncake store extension, found {len(store_modules)}")
    store_so = store_modules[0].resolve()
    master_rc, master_binary = check_master(package_root)

    engine_ldd = check_ldd(engine_so, ("libibverbs.so.1", *HIP_LIBRARIES))
    store_ldd = check_ldd(store_so, ("libibverbs.so.1", *HIP_LIBRARIES))
    check_ldd(master_binary, ("libibverbs.so.1",))
    hip_version = hip_runtime_version(engine_ldd)

    report = {
        "package": PACKAGE,
        "version": installed,
        "wheel": {"filename": lock["filename"], "sha256": lock["sha256"]},
        "python": platform.python_version(),
        "store": "ok",
        "transfer_engine": "ok",
        "mooncake_master_help_rc": master_rc,
        "hip_runtime_version": hip_version,
        "hip_linkage": {
            "engine": {name: engine_ldd[name] for name in HIP_LIBRARIES},
            "store": {name: store_ldd[name] for name in HIP_LIBRARIES},
        },
        "files_sha256": {
            engine_so.name: sha256_file(engine_so),
            store_so.name: sha256_file(store_so),
            master_binary.name: sha256_file(master_binary),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
