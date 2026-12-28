"""Exercise upgrade checks without network, vLLM imports or a real GPU."""

import json
import subprocess
from pathlib import Path

import pytest

from vllm_cdna2 import runtime, upgrade
from vllm_cdna2.cli import compat
from vllm_cdna2.models.ergo.ergo_dspark import check_registry


def test_runtime_change_propagates_and_remains_exact(monkeypatch):
    lock = dict(runtime.runtime(), vllm="1.2.3", rocm="11.2")
    monkeypatch.setattr(runtime, "read", lambda _: lock)
    assert runtime.source_dir() == Path("staging/vllm-1.2.3")
    assert runtime.source_dir(Path("other")) == Path("other/vllm-1.2.3")
    assert runtime.rocm_build() == "1.2.3+rocm112"
    monkeypatch.setattr(runtime, "version", lambda _: runtime.rocm_build())
    assert runtime.check_version() == runtime.rocm_build()
    monkeypatch.setattr(runtime, "version", lambda _: "1.2.4+rocm112")
    with pytest.raises(RuntimeError, match="Expected vLLM"):
        runtime.check_version()
    for key in ("vllm", "rocm", "vllm_commit", "vllm_python_sha256", "stock_image"):
        with pytest.raises(ValueError):
            runtime.validate_lock(dict(lock, **{key: "latest"}))


def test_nano_checks_lazy_imports_and_declared_fields(tmp_path):
    package = tmp_path / "cdna2_nano"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('must not import')")
    binding = package / "integration.py"
    binding.write_text("def lazy():\n    from vllm import ModelRegistry\n")
    for (module, name), fields in compat.NANO_FIELDS.items():
        path = tmp_path.joinpath(*module.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"class {name}:\n" + "".join(f"    {key}: int\n" for key in fields))
    (tmp_path / "vllm/__init__.py").write_text("raise AssertionError()\nModelRegistry = None\n")
    assert compat.check_nano(tmp_path, package) == 1
    gdn = tmp_path / "vllm/v1/attention/backends/gdn_attn.py"
    gdn.write_text(gdn.read_text().replace("    spec_token_indx:", "    # spec_token_indx:"))
    binding.write_text("from vllm import Missing\n")
    with pytest.raises(ValueError) as exc:
        compat.check_nano(tmp_path, package)
    assert "GDNAttentionMetadata.spec_token_indx" in str(exc.value)
    assert "vllm.Missing" in str(exc.value)
    with pytest.raises(ValueError, match="Expected exact"):
        compat.check_release(tmp_path)


def test_ergo_registration_keeps_draft_resolution_and_serving_guard():
    registry = (
        '"Qwen3DSparkModel": ("qwen3_dspark", "Qwen3DSparkForCausalLM"),\n'
        '"DSparkDraftModel": ("vllm.models.deepseek_v4", "DSparkDeepseekV4ForCausalLM")'
    )
    speculative = (
        'initial_architecture == "DSparkDraftModel" and hf_config.model_type == "qwen3"\n'
        'hf_config.update({"architectures": ["Qwen3DSparkModel"]})'
    )
    updated = registry + '\n"ErgoForCausalLM": ("vllm.models.ergo", "ErgoForCausalLM")'
    for text in (registry, updated):
        assert not check_registry(text, speculative)["serving"]
        with pytest.raises(ValueError):
            check_registry(text, speculative.replace("qwen3", "unknown"))
    with pytest.raises(ValueError):
        check_registry(updated.replace("vllm.models.ergo", "other"), speculative)


def test_release_lock_is_separate_and_matches_checkout(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.org",
                *args,
            ],
            cwd=tmp_path,
            text=True,
        ).strip()

    git("init", "--quiet")
    source = tmp_path / "vllm/__init__.py"
    source.parent.mkdir()
    source.write_bytes(b"raise AssertionError('never imported')\n")
    git("add", "--", "vllm")
    git("commit", "--quiet", "-m", "test release")
    git("tag", "v1.2.3")
    baseline = runtime.runtime()
    original = compat.source_identity(tmp_path)[1]
    monkeypatch.setattr(upgrade, "check_source", lambda root, site, drift: original if drift else None)
    monkeypatch.setattr(upgrade, "check_nano", lambda root, package: 22)
    monkeypatch.setattr(upgrade, "registry_digest", lambda tag: {"v1.2.3-rocm": "sha256:" + "a" * 64}[tag])
    out = tmp_path / "candidate/runtime.lock.json"
    args = tmp_path, tmp_path, tmp_path, "1.2.3", "11.2", out
    upgrade.prepare(*args)
    lock = json.loads(out.read_text())
    assert lock == dict(
        baseline,
        vllm="1.2.3",
        rocm="11.2",
        vllm_commit=git("rev-parse", "HEAD"),
        vllm_python_sha256=original,
        stock_image="docker.io/vllm/vllm@sha256:" + "a" * 64,
    )
    assert runtime.runtime() == baseline
    with pytest.raises(FileExistsError):
        upgrade.prepare(*args)
    with pytest.raises(ValueError, match="development"):
        upgrade.release_commit(tmp_path, "main")
    source.write_bytes(b"modified\n")
    with pytest.raises(ValueError, match="Python files"):
        upgrade.release_commit(tmp_path, "1.2.3")
    git("commit", "-am", "changed", "--quiet")
    with pytest.raises(ValueError, match="does not match"):
        upgrade.release_commit(tmp_path, "1.2.3")


def test_metrics_relocation_only_changes_drift_inspection(tmp_path):
    from vllm_cdna2.cli.compat import speculative_metrics_module

    old = "vllm.v1.spec_decode.metrics"
    new = "vllm.v1.metrics.spec_decode"
    assert speculative_metrics_module(tmp_path, drift=True) == old
    moved = tmp_path / "vllm/v1/metrics/spec_decode.py"
    moved.parent.mkdir(parents=True)
    moved.touch()
    assert speculative_metrics_module(tmp_path, drift=False) == old
    assert speculative_metrics_module(tmp_path, drift=True) == new
    prior = tmp_path / "vllm/v1/spec_decode/metrics.py"
    prior.parent.mkdir()
    prior.touch()
    assert speculative_metrics_module(tmp_path, drift=True) == old
