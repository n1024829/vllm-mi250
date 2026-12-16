"""Intuit remains opt-in. Synthetic evidence exercises the same verifier as the device job."""
import io
import json
from unittest.mock import patch

import pytest

from cdna2 import dspark, serve
from cdna2.io import read, rows, save, save_rows, sha
from cdna2.models import MINI, git_blob_id
from scripts import dspark_fake as fake, intuit_study as study
from scripts.mi210 import native


def test_separate_pinned_locks_and_bounded_stage(tmp_path, monkeypatch):
    original, candidate = study.locks().values()
    assert original["sha256"] != candidate["sha256"]
    assert original["tensors"] == candidate["tensors"] == 54
    assert original["target_revision"] == candidate["target_revision"] == dspark.REVISION
    with pytest.raises(ValueError, match="variant"):
        dspark.draft_lock("latest")
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_bytes(b"mini")
    header = b'{"w":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}}'
    data = len(header).to_bytes(8, "little") + header + bytes(4)
    (target / dspark.WEIGHT).write_bytes(data[:-1] + b"x")
    raw = tmp_path / "other"
    raw.write_bytes(data)
    meta = dict(name=dspark.WEIGHT, size=len(data), sha256=sha(target / dspark.WEIGHT))
    lock = dict(revision=dspark.REVISION, files=[meta, dict(name="config.json", git_blob=git_blob_id(b"mini"))])
    monkeypatch.setattr(dspark, "models", lambda: {MINI: lock})
    monkeypatch.setattr(dspark, "LIMIT", len(data))
    monkeypatch.setattr(dspark, "INTUIT_WEIGHT", dict(meta, sha256=sha(raw)))
    monkeypatch.setattr(dspark, "profile", lambda: {})
    monkeypatch.setattr(dspark, "shapes", lambda c: {"w": (2,)})
    out = tmp_path / "intuit"
    response = io.BytesIO(data + b"extra")
    response.status, response.headers = 200, {}
    with patch.object(dspark.urllib.request, "urlopen", return_value=response) as fetch:
        with pytest.raises(ValueError, match="cap"):
            dspark.stage(target, out, variant="intuit", cap_bytes=len(data)-1)
        with pytest.raises(ValueError, match="SHA-256"):
            dspark.stage(target, out, variant="intuit", local=target / dspark.WEIGHT)
        assert not out.exists() and not fetch.called
        result = dspark.stage(target, out, variant="intuit", cap_bytes=len(data))
        fetch.assert_called_once_with(
            f"https://huggingface.co/{dspark.INTUIT}/resolve/{dspark.INTUIT_REVISION}/mtp.safetensors", timeout=120)
    assert (out / dspark.WEIGHT).read_bytes() == data
    with pytest.raises(ValueError, match="SHA-256"):
        dspark.verify_draft(out)
    monkeypatch.setenv("CDNA2_DSPARK_VARIANT", "intuit")
    assert dspark.runtime_draft(out) == result
    assert result["draft_revision"] == dspark.INTUIT_REVISION
    (out / "config.json").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="config"):
        dspark.runtime_draft(out)


def test_serve_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("CDNA2_DSPARK_VARIANT", "intuit")
    trial = dict(runtime="plugin", method="dspark", mtp=str(tmp_path))
    for variant in (None, "original", "intuit"):
        cfg = dict(trial, dspark_variant=variant) if variant else trial
        with (patch("socket.socket"), patch("subprocess.Popen", side_effect=RuntimeError("offline")) as start,
              pytest.raises(RuntimeError, match="offline"), serve.serving(cfg, tmp_path)):
            pytest.fail("Unexpected server")
        assert start.call_args.kwargs["env"].get("CDNA2_DSPARK_VARIANT") == variant


def test_plan_and_matrix():
    fixed = {k: {"argv": ["--proof-v2"]} for k in study.device.PREREQUISITES}
    with pytest.raises(ValueError):
        native.profile(fixed, intuit=True)
    jobs = native.profile(fixed, graph_only=True, intuit=True)
    assert len(jobs) == 22 and list(jobs)[18:] == list(study.JOBS)
    for i, name in enumerate(study.JOBS, 18):
        assert jobs[name]["needs"] == list(jobs)[:i]
        assert jobs[name]["argv"][-3:] == ["--job", name, "--execute"]
    assert len(native.profile(fixed, graph_only=True)) == 24


def test_rehearsal_bound_to_worker_and_order(tmp_path):
    root = tmp_path / "round"
    report = study.rehearse(root, fake.synthetic(), 2, 1)
    assert report["source"] == "synthetic" and len(report["draft_proofs"]) == 4
    assert report["summary"]["requests"] == 8 and len(report["pairs"]) == 4
    assert report["summary"]["paired_total_speedup"] == 1
    directory = root / "intuit/dspark-0"
    trial = read(directory / "trial.json")
    assert trial["dspark_variant"] == "intuit"
    assert json.loads(read(directory / "server-command.json")[-1])["model"] == trial["mtp"]
    save(directory / "draft-checkpoint.json", dspark.draft_lock())
    with pytest.raises(ValueError, match="worker checkpoint"):
        study.verify(root)
    save(directory / "draft-checkpoint.json", dspark.draft_lock("intuit"))
    order = rows(root / "order.jsonl")
    order[2]["start"] = order[0]["start"]
    save_rows(root / "order.jsonl", order)
    with pytest.raises(ValueError, match="reused"):
        study.verify(root)


def test_mismatch_never_publishes(tmp_path):
    root = tmp_path / "round"
    with pytest.raises(ValueError, match="Greedy IDs"):
        study.rehearse(root, fake.synthetic(), 1, 1, study.Simulation("ids"))
    assert not (root / "result.json").exists()


def test_acceptance_and_paired_speedup():
    def arm(seconds, steps, first):
        counters = dict(steps=steps, proposed=7*steps, verified=7*steps, accepted=first,
                        **{f"pos{i}": first if i == 0 else 0 for i in range(7)})
        return dict(total_s=seconds, throughput_tps=5/seconds, ttft_s=0.1, peak_hbm_bytes=2,
                    decode_tps=4/(seconds-.1), counters=counters)

    batches = [dict(lengths=[5], finishes=["length"], original=arm(a, 4, 0), intuit=arm(b, 3, 1))
               for a, b in ((2, 1), (8, 2), (6, 6))]
    result = study.score(batches)
    assert result["paired_total_speedup"] == 2
    assert result["intuit"]["acceptance"] == 1/21
    assert result["intuit"]["emitted_per_step"] == 4/3
    assert result["original"]["first_rejected"] == 12 and result["capped"] == 3
    batches[0]["intuit"]["counters"]["pos6"] = 3
    with pytest.raises(ValueError, match="counters"):
        study.score(batches)
