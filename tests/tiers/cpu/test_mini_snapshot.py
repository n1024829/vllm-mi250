"""Offline coverage for the single-mount Mini DSpark experiment."""
import ast
import json
import sys
from types import SimpleNamespace as NS

import pytest

from cdna2 import dspark, mini_kv_dspark as joint, models, serve
from cdna2.io import save, sha
from scripts import mini_dspark_serve as app


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    header = b'{"w":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}}'
    body = len(header).to_bytes(8, "little") + header + bytes(4)
    files = []
    for name, data in (("config.json", b"mini"), (dspark.WEIGHT, body),
                       (dspark.TARGET_WEIGHT, b"target"), ("hf_quant_config.json", b"{}")):
        path = root / name
        path.write_bytes(data)
        files.append(dict(name=name, size=len(data), sha256=sha(path), git_blob=models.git_blob_id(data)))
    (root / ".cache").mkdir()
    lock = {models.MINI: dict(revision=dspark.REVISION, files=files)}
    monkeypatch.setattr(models, "models", lambda: lock)
    monkeypatch.setattr(dspark, "models", lambda: lock)
    monkeypatch.setattr(dspark, "LIMIT", len(body))
    monkeypatch.setattr(dspark, "profile", lambda: {})
    monkeypatch.setattr(dspark, "shapes", lambda c: {"w": (2,)})
    return root


@pytest.mark.parametrize("bad", ["missing", "hash", "config", "link", "directory", "shard", "target"])
def test_snapshot_integrity(snapshot, bad, monkeypatch):
    path = snapshot / dspark.WEIGHT
    assert dspark.verify_draft(snapshot)["sha256"] == sha(path)
    if bad == "missing":
        path.unlink()
    elif bad == "hash":
        path.write_bytes(path.read_bytes()[:-1] + b"x")
    elif bad == "config":
        (snapshot / "config.json").write_bytes(b"drift")
    elif bad == "link":
        copy = path.rename(snapshot / "copy")
        try:
            path.symlink_to(copy)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows can deny link creation. Keep a valid file so the
            # rejection still depends on the symlink check alone.
            copy.rename(path)
            cls = type(path)
            original = cls.is_symlink
            monkeypatch.setattr(cls, "is_symlink", lambda p: p == path or original(p))
    elif bad == "directory":
        path.unlink()
        path.mkdir()
    elif bad == "shard":
        (snapshot / "extra.safetensors").touch()
    else:
        (snapshot / dspark.TARGET_WEIGHT).write_bytes(b"change")
    if bad == "target":
        with pytest.raises(ValueError, match="Invalid Mini snapshot"):
            app.plan(snapshot.parent, snapshot, "probabilistic")
    else:
        with pytest.raises(ValueError):
            dspark.verify_draft(snapshot)


def test_loader_patterns_and_paths():
    spec = NS(model="/model", target_model_config=NS(model="/model"))
    def loader(path, name):
        # Inspect the actual classes without importing vLLM or ROCm.
        tree = ast.parse((models.ROOT / path).read_bytes())
        cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
        patterns, = [ast.literal_eval(n.value) for n in cls.body if isinstance(n, ast.Assign)
                     and getattr(n.targets[0], "id", None) == "allow_patterns_overrides"]
        return NS(allow_patterns_overrides=patterns)

    target = loader("cdna2/mini.py", "Inkling2LoopForConditionalGeneration")
    draft = loader("plugin/cdna2_inkling/dspark.py", dspark.ARCH)
    assert dspark.snapshot_loaders(target, draft, spec, "/model") == dict(
        root="/model", target=dspark.TARGET_WEIGHT, draft=dspark.WEIGHT)
    for first, second, path in ((draft, target, "/model"), (target, draft, "/mtp"), (target, target, "/model")):
        with pytest.raises(ValueError):
            dspark.snapshot_loaders(first, second, spec, path)
    for path in ("/model", "/mtp"):
        args = serve.serve_command(dict(runtime="plugin", method="dspark", checkpoint="/model", mtp=path))
        cfg = json.loads(args[args.index("--speculative-config") + 1])
        assert cfg["model"] == path and cfg["draft_sample_method"] == "greedy"
    with pytest.raises(ValueError, match="absolute Mini MTP"):
        serve.serve_command(dict(runtime="plugin", method="dspark", checkpoint="/model", mtp="mtp"))
    with pytest.raises(ValueError):
        serve.mini_dspark_command("probabilistic", joint.LONG, bundled=True)


@pytest.mark.parametrize("sampler", joint.SAMPLERS)
def test_snapshot_command(snapshot, monkeypatch, sampler):
    root = snapshot.parent
    def prepare(builds, *, bf16_only):
        assert builds == root and bf16_only
        return {"bf16": "verified"}
    monkeypatch.setattr(app.bench, "prepare", prepare)
    settings = app.plan(root, snapshot, sampler)
    output = root / "results"
    cmd = app.docker_command(settings, snapshot, output)
    assert not output.exists() and cmd.count("--mount") == 3
    assert f"type=bind,src={snapshot},dst=/model,readonly" in cmd
    assert not any("/mtp" in arg for arg in cmd)
    assert "VLLM_SERVER_DEV_MODE=0" in cmd and "VLLM_SERVER_DEV_MODE=1" not in cmd
    assert "CDNA2_MINI_INT8_KV" not in settings["env"] and settings["env"][joint.ENV] == sampler
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec["model"] == "/model" and spec["draft_sample_method"] == sampler
    assert spec["rejection_sample_method"] == "standard" and spec["num_speculative_tokens"] == 7
    assert json.loads(cmd[cmd.index("--override-generation-config") + 1]) == dict(
        temperature=1.0, top_p=1.0, top_k=-1)
    with pytest.raises(ValueError):
        app.docker_command(settings, snapshot, snapshot / "results")
    monkeypatch.setattr(sys, "argv", ["serve", str(root), str(snapshot), str(output)])
    monkeypatch.setattr(app.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected Docker start"))
    app.main()
    assert not output.exists()
    calls = []
    monkeypatch.setattr(app.subprocess, "run", lambda args, check: calls.append((args, check)))
    sys.argv.extend(["--sampler", sampler, "--run"])
    app.main()
    assert calls == [(cmd, True)]
    assert (output / "verifier-enable.json").is_file()
    assert app.read(output / "mini-dspark.json") == settings
    with pytest.raises(FileExistsError):
        app.main()
    assert len(calls) == 1


def test_receipts_require_loader_match_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "expert_formats", lambda *args: ())
    monkeypatch.setattr(app.bench, "check", lambda *args: None)
    save(tmp_path / "hf_quant_config.json", {})
    settings = dict(snapshot=dict(loaders=dict(draft=dspark.WEIGHT)))
    save(tmp_path / "snapshot.json", settings["snapshot"])
    proof = dict(speculator="MiniDSparkSpeculator", modes=["decode-graph"], width=8)
    save(tmp_path / "draft-execution.json", proof)
    app.check(settings, tmp_path, tmp_path)
    save(tmp_path / "draft-execution.json", dict(proof, modes=["eager", "decode-graph"]))
    with pytest.raises(ValueError, match="replay"):
        app.check(settings, tmp_path, tmp_path)
    save(tmp_path / "snapshot.json", {})
    with pytest.raises(ValueError, match="loader"):
        app.check(settings, tmp_path, tmp_path)
