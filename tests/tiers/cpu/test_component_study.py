"""Offline contracts for the post-Mini MI210 component checks."""
import pytest

from cdna2.io import read, save, save_rows, sha
from scripts.mi210 import component_study as study


def test_scope_and_reserve(tmp_path):
    assert set(study.LIMITS) == {"small-nvfp4", "small-mxfp8", "ergo-mxfp4", "tiny-ergo"}
    assert sum(study.LIMITS.values()) == 30 * 60
    assert study.RESERVE == 75 * 60
    now = [0]

    def execute(job, path, limit):
        now[0] += limit - 1
        save(path/"check.json", job)

    out = tmp_path/"run"
    report = study.schedule(out, {}, execute, study.RESERVE + 3*480, lambda: now[0])
    assert report["status"] == "partial"
    assert [report["jobs"][job]["status"] for job in study.LIMITS] == ["passed"]*3 + ["skipped"]
    assert not (out/"tiny-ergo").exists()
    save(out/"ergo-mxfp4/check.json", "changed")
    with pytest.raises(ValueError, match="evidence"):
        study.audit(out)


def test_numerical_failure_preserves_independent_jobs(tmp_path):
    def execute(job, path, limit):
        if job == "small-nvfp4":
            raise ValueError("mismatch")
        save(path/"check.json", job)

    out = tmp_path/"run"
    result = study.schedule(out, {}, execute, 9000, lambda: 0)
    assert result["status"] == "partial"
    assert result["jobs"]["tiny-ergo"]["status"] == "passed"
    assert read(out/"small-nvfp4/failure.json")["reason"] == "mismatch"


@pytest.mark.parametrize("error", [TimeoutError, RuntimeError])
def test_hard_stop(tmp_path, error):
    def execute(*args):
        raise error

    out = tmp_path/"run"
    with pytest.raises(error):
        study.schedule(out, {}, execute, 9000, lambda: 0)
    result = study.audit(out)
    assert result["status"] == "stopped"
    assert list(result["jobs"]) == ["small-nvfp4"]
    assert result["jobs"]["small-nvfp4"]["error"] == error.__name__


@pytest.mark.parametrize("manifest", study.MINI_MANIFESTS)
def test_live_mini_required(tmp_path, manifest):
    path = tmp_path/"summary.json"
    report = dict(status="complete", synthetic=False, manifest_sha256=manifest,
                  plan_sha256=study.MINI_MANIFESTS[manifest], short=dict(config="bf16/greedy"),
                  long=dict(winner="bf16", sampler="greedy"),
                  attempts=[dict(stage=k, config="bf16/greedy", status="passed", result_sha256="1"*64)
                            for k in ("screen","finalist","long")])
    save(path, report)
    expected = sha(path)
    study.mini_ready(path, expected)
    for changes in (dict(synthetic=True), dict(status="stopped"), dict(manifest_sha256="other"),
                    dict(plan_sha256="changed"), dict(attempts=[]), dict(attempts=report["attempts"][-1:]),
                    dict(attempts=report["attempts"][:-1]),
                    dict(attempts=report["attempts"][:-1]+[dict(report["attempts"][-1], status="failed")])):
        save(path, dict(report, **changes))
        with pytest.raises(ValueError, match="completed device"):
            study.mini_ready(path, sha(path))
        with pytest.raises(ValueError, match="Changed"):
            study.mini_ready(path, expected)


@pytest.mark.parametrize("job", study.FORMATS)
def test_device_contract(tmp_path, monkeypatch, job):
    model, fmt = study.FORMATS[job]
    sizes = [(4096, 8192), (8192, 4096)] if model == study.ERGO else [(4608, 4608), (4608, 2304)]
    variants = ["control", "direct", "lookup"] + (["packed"] if fmt == "nvfp4" else [])
    cases = [dict(down=bool(i), model=model, fmt=fmt, n=n, k=k,
                  checks={v: dict(values=16*n, different=0) for v in variants})
             for i, (n, k) in enumerate(sizes)]
    counts = {"nvfp4": [28, 56], "mxfp8": [14, 28], "mxfp4": [32, 16]}[fmt]

    def grouped(torch, trial, out):
        assert (trial["model"], trial["format"]) == (model, fmt)
        assert trial["cases"] == [[1, "reuse"], [2, "spread"], [4, "reuse"], [16, "skew"]]
        save_rows(out/"accuracy.jsonl", [{"verdict": "pass"}] * (65 if model == study.ERGO else 35))

    def official(torch, trial, out):
        assert trial["sample_cap_bytes"] == study.SAMPLE_BYTES
        save_rows(out/"accuracy.jsonl", [
            dict(verdict="pass", source=dict(tensor=name, rows=n, model=model, format=fmt))
            for name, n in zip(("up", "down"), counts, strict=True)])
        return {"verdict": "provisional"}

    def project(torch, target, precision, down, device):
        assert (target, precision, device) == (model, fmt, "cuda:0")
        return cases[int(down)]

    monkeypatch.setattr(study.expert_gpu, "screen", grouped)
    monkeypatch.setattr(study.components, "official_components", official)
    monkeypatch.setattr(study.packed_probe, "case", project)
    result = study.expert_job(None, job, tmp_path, None, True)
    assert result["checkpoint_rows"] == sum(counts)
    assert result["variants"] == sorted(variants)
    assert read(tmp_path/"projections.json") == cases
    with pytest.raises(ValueError, match="projection"):
        study.check_projections(cases[:1], model, fmt, True)
    cases[1]["checks"]["lookup"]["different"] = 1
    with pytest.raises(ValueError, match="mismatched"):
        study.check_projections(cases, model, fmt, True)
    cases[1]["checks"].pop("lookup")
    with pytest.raises(ValueError, match="mismatched"):
        study.check_projections(cases, model, fmt, True)
