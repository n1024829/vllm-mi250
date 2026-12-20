import json
import runpy
from pathlib import Path

import pytest

from vllm_cdna2 import serve
from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.inkling2_mini import dflash, spec_bench

rehearsal = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/helpers/dspark_rehearse.py"))
fake, prom = rehearsal["fake"], rehearsal["prom"]


def config():
    return dict(
        target_layer_ids=[5, 23, 41, 48],
        mask_token_id=200056,
        block_size=8,
        conv_group_size=16,
        conv_kernel_size=2,
        selector_top_k=16,
        selector_rank=256,
        selector_softcap_mode="after_correction",
        final_logit_softcapping=30.0,
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(target_layer_ids=ids)
        for ids in (
            [-1],
            [5, 23, 41, 49],
            [6, 24, 42, 49],
            [5.0, 23, 41, 48],
            [5, 5, 23, 48],
            [23, 5, 41, 48],
            [True],
            None,
        )
    ]
    + [
        dict(selector_softcap_mode="before_correction"),
        dict(block_size=7),
        dict(mask_token_id=200058),
        dict(final_logit_softcapping=float("nan")),
    ],
)
def test_bad_draft(change):
    dflash.validate_config(config())
    with pytest.raises(ValueError):
        dflash.validate_config(dict(config(), **change))


def test_draft_lock(tmp_path, monkeypatch):
    root = tmp_path / "draft"
    root.mkdir()
    save(root / "config.json", dict(dflash_config=config()))
    weights = root / "model.safetensors"
    weights.write_bytes(b"sample")
    files = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in root.iterdir()}
    lock = read(dflash.DATA / "dflash2.lock.json")
    save(tmp_path / "dflash2.lock.json", dict(lock, files=files))
    monkeypatch.setattr(dflash, "DATA", tmp_path)
    assert dflash.verify_draft(root)["files"] == files
    weights.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="verification"):
        dflash.verify_draft(root)
    weights.write_bytes(b"sample")
    (root / "mask_embedding.pt").touch()
    with pytest.raises(ValueError, match="only"):
        dflash.verify_draft(root)


def test_speculative_flag_is_opt_in(tmp_path):
    trial = dict(runtime="plugin")
    base = serve.serve_command(trial)
    assert "--speculative-config" not in base
    trial["draft"] = str(tmp_path)
    cmd = serve.serve_command(trial)
    assert cmd[:-2] == base and cmd[-2] == "--speculative-config"
    assert json.loads(cmd[-1]) == dict(method="cdna2_dflash2", model=str(tmp_path), num_speculative_tokens=7)
    graph = serve.serve_command(dict(trial, mode="decode-graph"))
    sizes = json.loads(graph[graph.index("--compilation-config") + 1])
    assert sizes["decode_cudagraph_capture_request_sizes"] == [1, 2]
    assert sizes["prefill_cudagraph_capture_token_sizes"] == []
    for bad in (
        dict(runtime="legacy"),
        dict(prefix_cache=True),
        dict(tp=2),
        dict(draft="remote/model"),
        dict(mode="graph"),
    ):
        with pytest.raises(ValueError):
            serve.serve_command(dict(trial, **bad))


def test_spec_metrics():
    old, new = [spec_bench.metrics(prom(i, True), True) for i in (3, 8)]
    assert spec_bench.delta(old, new, 5, True)["accepted"] == 480
    for bad in (
        dict(steps=0),
        dict(accepted=2000),
        dict(verified=0),
        dict(decode_count=9),
        dict(accepted=old["accepted"]),
        dict(pos1=10000),
    ):
        with pytest.raises(ValueError):
            spec_bench.delta(old, dict(new, **bad), 5, True)
    for invalid in ("", prom(1, True) + "\n" + prom(2, True), prom(1, True).replace("224", "NaN")):
        with pytest.raises(ValueError):
            spec_bench.metrics(invalid, True)


@pytest.mark.parametrize("diverge,mode", [(False, "eager"), (True, "eager"), (False, "decode-graph")])
def test_spec_benchmark(tmp_path, diverge, mode):
    root = tmp_path / "results"
    if mode == "decode-graph":
        fake(tmp_path / "eager", "eager", method="dflash2", blocks=2)
    if diverge:
        with pytest.raises(ValueError, match="diverged"):
            fake(root, mode, fault="mismatch", method="dflash2", blocks=2)
    else:
        order = fake(root, mode, method="dflash2", blocks=2)
        assert order == [("none", 0), ("dflash2", 0), ("dflash2", 1), ("none", 1)]
    report = read(root / "result.json")
    assert report["accepted_per_step"] == 3 and report["acceptance"] == pytest.approx(3 / 7)
    assert report["greedy_parity"] is not diverge
    assert report["paired_decode_speedup"] == (None if diverge else 2)


@pytest.mark.parametrize(
    "fault", ["warmup", "mismatch", "cache", "memory", "position", "execution", "dispatch", "graph"]
)
def test_diagnostic_never_promotes_incomplete_evidence(tmp_path, fault):
    if fault == "graph":
        fake(tmp_path / "eager", "eager")
    out = tmp_path / "broken"
    with pytest.raises(ValueError):
        fake(out, "decode-graph" if fault == "graph" else "eager", fault=fault)
    result = read(out / "result.json")
    assert not result["gates_passed"] and result["paired_decode_speedup"] is None
    assert "paired_decode_speedup" not in result.get("dspark", {})


def test_graph_requires_complete_matching_eager_run(tmp_path):
    path = tmp_path / "eager"
    fake(path, "eager")
    report = read(path / "result.json")
    assert report["dspark"]["acceptance_by_position"] == [1, 0.75, 0.5, 0.375, 0.25, 0.125, 0]
    with pytest.raises(ValueError):
        spec_bench.require_eager(path, dict(report["plan"], build="changed"))
    save(path / "dspark-0/dispatch.json", {})
    with pytest.raises(ValueError):
        fake(tmp_path / "graph", "decode-graph")
    assert not (tmp_path / "graph").exists()
