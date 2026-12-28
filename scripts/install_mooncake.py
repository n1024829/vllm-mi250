#!/usr/bin/env python3
"""Download, verify and install the pinned Mooncake ROCm wheel from its lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from importlib.metadata import version
from pathlib import Path

PACKAGE = "mooncake-transfer-engine-rocm"
WHEEL_HOST = "files.pythonhosted.org"
SOURCE = "https://github.com/kvcache-ai/Mooncake"


def validate_lock(lock):
    if not isinstance(lock, dict) or lock.get("schema_version") != 1:
        raise ValueError("Invalid Mooncake lock schema")
    if lock.get("package") != PACKAGE:
        raise ValueError("Unexpected Mooncake package")
    package_version = lock.get("version")
    if not isinstance(package_version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", package_version):
        raise ValueError("Invalid Mooncake version")
    tags = [lock.get(key) for key in ("python_tag", "abi_tag", "platform_tag")]
    if not all(isinstance(tag, str) and re.fullmatch(r"[a-z0-9_]+", tag) for tag in tags):
        raise ValueError("Invalid Mooncake wheel tags")
    python_tag, abi_tag, platform_tag = tags
    if not re.fullmatch(r"cp\d{3}", python_tag) or abi_tag != python_tag:
        raise ValueError("Expected a CPython wheel")
    if not platform_tag.startswith("manylinux_") or not platform_tag.endswith("_x86_64"):
        raise ValueError("Expected a manylinux x86_64 wheel")
    filename = lock.get("filename")
    expected = f"mooncake_transfer_engine_rocm-{package_version}-{python_tag}-{abi_tag}-{platform_tag}.whl"
    if filename != expected:
        raise ValueError("Mooncake wheel filename does not match version and tags")
    digest = lock.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid Mooncake wheel SHA-256")
    url = lock.get("url")
    if not isinstance(url, str):
        raise ValueError("Invalid Mooncake wheel URL")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != WHEEL_HOST or parsed.query or parsed.fragment:
        raise ValueError("Mooncake wheel URL must be a pinned HTTPS files.pythonhosted.org URL")
    if parsed.path.rsplit("/", 1)[-1] != filename:
        raise ValueError("Mooncake wheel URL does not match filename")
    if lock.get("requires_python") != ">=3.10" or lock.get("license") != "Apache-2.0":
        raise ValueError("Unexpected Mooncake wheel metadata")
    if lock.get("source") != SOURCE:
        raise ValueError("Unexpected Mooncake source")
    return lock


def check_python(lock, version_info=None):
    version_info = version_info or sys.version_info
    match = re.fullmatch(r"cp(\d)(\d+)", lock["python_tag"])
    if not match or tuple(version_info[:2]) != (int(match.group(1)), int(match.group(2))):
        raise RuntimeError(
            f"Mooncake wheel tag {lock['python_tag']} does not match Python "
            f"{version_info[0]}.{version_info[1]}"
        )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_wheel(path, expected):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Mooncake wheel SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def download(url, destination, digest):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "vllm-cdna2-mooncake-installer/1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                if urllib.parse.urlsplit(response.geturl()).scheme != "https":
                    raise ValueError("Mooncake wheel download left HTTPS")
                with destination.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            verify_wheel(destination, digest)
            return destination
        except Exception as exc:
            last_error = exc
            destination.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(attempt)
    raise RuntimeError(f"Failed to download locked Mooncake wheel: {last_error}") from last_error


def install(wheel, lock):
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "--no-deps",
        "--no-index",
        "--no-cache-dir",
        "--disable-pip-version-check",
        str(wheel),
    ]
    subprocess.run(command, check=True)
    installed = version(lock["package"])
    if installed != lock["version"]:
        raise RuntimeError(f"Expected Mooncake {lock['version']}, installed {installed}")
    print(
        f"Installed {lock['package']} {lock['version']} from {lock['filename']} (sha256 {lock['sha256']})",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path, help="Mooncake lock JSON")
    parser.add_argument(
        "--wheel", type=Path, help="Verify and install an existing wheel instead of downloading it"
    )
    args = parser.parse_args(argv)
    lock = validate_lock(json.loads(args.lock.read_text(encoding="utf-8")))
    check_python(lock)
    if args.wheel:
        verify_wheel(args.wheel, lock["sha256"])
        install(args.wheel, lock)
        return 0
    with tempfile.TemporaryDirectory(prefix="mooncake-") as directory:
        wheel = download(lock["url"], Path(directory) / lock["filename"], lock["sha256"])
        install(wheel, lock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
