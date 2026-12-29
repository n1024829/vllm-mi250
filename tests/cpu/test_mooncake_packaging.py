"""Check the pinned Mooncake wheel lock, installer validation and smoke helpers."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from scripts import install_mooncake, mooncake_smoke

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "src/vllm_cdna2/data/mooncake.lock.json"
RUNTIME_PATH = ROOT / "src/vllm_cdna2/data/runtime.lock.json"


def load_hygiene():
    spec = importlib.util.spec_from_file_location("hygiene", ROOT / ".github/hygiene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HYGIENE = load_hygiene()


def lock_data():
    return json.loads(LOCK_PATH.read_text())


def test_mooncake_lock_pins_tested_wheel_and_runtime():
    lock = lock_data()
    runtime = json.loads(RUNTIME_PATH.read_text())
    assert lock["schema_version"] == 1
    assert lock["package"] == "mooncake-transfer-engine-rocm"
    assert lock["version"] == "0.3.14"
    assert lock["filename"] == ("mooncake_transfer_engine_rocm-0.3.14-cp314-cp314-manylinux_2_35_x86_64.whl")
    assert lock["sha256"] == "090eca35ae244000f45dcd064c1790c24cc67b95bbc21c25024be6199c6fd0fc"
    assert lock["url"] == (
        "https://files.pythonhosted.org/packages/f5/7c/"
        "e9ddfc54ace2864fe45baa89c53d042e9c962d476ddcb803eb52bf310b3d/"
        "mooncake_transfer_engine_rocm-0.3.14-cp314-cp314-manylinux_2_35_x86_64.whl"
    )
    assert lock["requires_python"] == ">=3.10"
    assert lock["license"] == "Apache-2.0"
    assert lock["runtime"] == {
        "vllm": runtime["vllm"],
        "vllm_build": "0.35.0+rocm101",
        "vllm_commit": runtime["vllm_commit"],
        "rocm": runtime["rocm"],
        "stock_image": runtime["stock_image"],
        "python": "3.14.10",
        "glibc": "2.35",
        "torch": "2.13.0+rocm10.1.0",
        "hip": "7.16.26385",
    }
    assert lock["dependencies"] == {"aiohttp": "3.14.5", "requests": "2.34.2", "msgpack": "1.2.3"}
    assert lock["tested"] == "2026-12-28"
    assert HYGIENE.mooncake_lock_errors(lock, runtime) == []


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        (None, "schema_version", 2),
        (None, "package", "mooncake-transfer-engine"),
        (None, "version", "0.3.15"),
        (None, "sha256", "latest"),
        (None, "url", "http://files.pythonhosted.org/mooncake.whl"),
        (None, "url", "https://example.com/mooncake.whl"),
        (None, "requires_python", ">=3.11"),
        (None, "license", "MIT"),
        (None, "source", "https://example.com/Mooncake"),
        (None, "tested", "28-12-2026"),
        ("runtime", "vllm", "0.36.0"),
        ("runtime", "stock_image", "docker.io/vllm/vllm@sha256:" + "0" * 64),
        ("runtime", "python", ""),
        ("dependencies", "aiohttp", "latest"),
    ],
)
def test_hygiene_rejects_mooncake_lock_drift(section, key, value):
    lock = copy.deepcopy(lock_data())
    if section:
        lock[section][key] = value
    else:
        lock[key] = value
    runtime = json.loads(RUNTIME_PATH.read_text())
    assert HYGIENE.mooncake_lock_errors(lock, runtime)


def test_installer_validates_lock_tags_and_wheel_hash(tmp_path):
    lock = install_mooncake.validate_lock(lock_data())
    assert lock["package"] == "mooncake-transfer-engine-rocm"
    install_mooncake.check_python(lock, (3, 14))
    with pytest.raises(RuntimeError):
        install_mooncake.check_python(lock, (3, 11))
    for bad in (
        dict(lock, sha256="latest"),
        dict(lock, filename=lock["filename"].replace("cp314", "cp312")),
        dict(lock, url="http://files.pythonhosted.org/" + lock["filename"]),
        dict(lock, version="0.3.15"),
    ):
        with pytest.raises(ValueError):
            install_mooncake.validate_lock(bad)
    wheel = tmp_path / lock["filename"]
    wheel.write_bytes(b"test wheel payload\n")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert install_mooncake.verify_wheel(wheel, digest) == digest
    with pytest.raises(ValueError):
        install_mooncake.verify_wheel(wheel, "0" * 64)


def test_smoke_lock_parser_rejects_other_packages(tmp_path):
    lock = lock_data()
    assert mooncake_smoke.load_lock(LOCK_PATH) == lock
    broken = tmp_path / "mooncake.lock.json"
    broken.write_text(json.dumps(dict(lock, package="other")))
    with pytest.raises(ValueError):
        mooncake_smoke.load_lock(broken)


def test_installer_force_reinstalls_verified_wheel(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        install_mooncake.subprocess, "run", lambda command, check: calls.append((command, check))
    )
    monkeypatch.setattr(install_mooncake, "version", lambda name: "0.3.14")
    lock = install_mooncake.validate_lock(lock_data())
    wheel = tmp_path / lock["filename"]
    install_mooncake.install(wheel, lock)
    ((command, check),) = calls
    assert check is True
    assert "--force-reinstall" in command
    assert "--no-deps" in command and "--no-index" in command
    assert command[-1] == str(wheel)
