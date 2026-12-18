"""CPU-only startup counters, redaction and incomplete evidence."""
from collections import namedtuple
import json
import sys
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest

from cdna2.io import read, save, sha
from scripts.mi210 import graph_memory as gm, graph_next


def fixture(case):
    _, sizes, draft = gm.CASES[case]
    snapshot = [500, 100, 200]
    groups = []
    if sizes:
        for role in (["target", "draft"] if draft else ["target"]):
            groups.append(dict(role=role, pool=0, before=snapshot, after=snapshot,
                               shapes=[[n, n*(8 if draft else 1), n*10] for n in reversed(sizes)]))
    return dict(weights_bytes=100, budget_bytes=1000, kv_budget_bytes=700-len(sizes),
                peak_bytes=980, kv_tokens=9000-len(sizes), transient_bytes=15,
                ready=snapshot, graphs=groups, estimate_bytes=90*len(sizes),
                capture_bytes=100*len(sizes), profile_bytes=123 if sizes else None)


def test_full_sweep_and_offline_differences(tmp_path):
    root = tmp_path/"graph-memory"
    for case in gm.CASES:
        save(root/(case+".json"), dict(fixture(case), private="secret"))
    report = gm.collect(tmp_path/"long-headroom")
    assert "secret" not in json.dumps(report) and "stop" not in report
    comparison = gm.compare(report)
    assert comparison["missing"] == []
    assert comparison["cases"]["eight"]["full_deltas_bytes"] == dict(target=360, draft=360)
    assert comparison["cases"]["eight"]["residual_bytes"] == 80
    assert comparison["cases"]["eight"]["estimate_error_bytes"] == -80
    assert comparison["differences"]["eight minus four"] == dict(
        capture_bytes=400, kv_budget_bytes=-4, kv_tokens=-4, peak_bytes=0)
    assert comparison["differences"]["eight minus widest"]["capture_bytes"] == 700
    assert comparison["differences"]["eight minus eager"]["capture_bytes"] == 800
    assert comparison["cases"]["ordinary8"]["full_deltas_bytes"] == dict(target=360)


def test_late_failure_and_redaction(tmp_path):
    base, probes = tmp_path/"long-headroom", tmp_path/"graph-memory"
    (base/"server").mkdir(parents=True)
    (base/"server/server.log").write_text(
        "secret Graph capturing finished in 9 secs, took 0.22 GiB\n"
        "Graph capturing finished in 12 secs, took 0.41 GiB\n")
    save(probes/"four.json", fixture("four"))
    save(probes/"stop.json", dict(case="eight", reason="failed", raw="secret"))
    save(probes/"eight/progress.json", dict(role="target", finished=3))
    (probes/"eight/server.log").write_text("HIP out of memory secret")
    report = gm.collect(base)
    assert "secret" not in json.dumps(report)
    assert report["long_capture_log_gib"] == [.22, .41]
    assert report["stop"] == dict(case="eight", reason="failed", last_manager="target",
                                  finished=3, oom_in_log=True)
    assert gm.compare(report)["differences"] == {}
    assert list(report["cases"]) == ["four"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "order", "width", "draft", "nonfinite",
                                  "boolean", "pool", "impossible", "no-capture"])
def test_refuse_unproved_capture(fault):
    row = fixture("eight")
    target, draft = row["graphs"]
    shapes = target["shapes"]
    if fault == "missing":
        shapes.pop()
    if fault == "duplicate":
        shapes[1] = shapes[0]
    if fault == "order":
        shapes.reverse()
    if fault == "width":
        shapes[0][1] = 8
    if fault == "draft":
        draft["role"] = "target"
    if fault == "nonfinite":
        shapes[0][2] = float("nan")
    if fault == "boolean":
        row["estimate_bytes"] = True
    if fault == "pool":
        target["pool"] = 1
    if fault == "impossible":
        row["ready"] = [500, 100, 99]
    if fault == "no-capture":
        row["capture_bytes"] = 0
    with pytest.raises(ValueError):
        gm.check("eight", row)


def test_eager_refuses_graph_evidence():
    with pytest.raises(ValueError):
        gm.check("eager", fixture("eight"))


def test_worker_hooks_ignore_profile_restore_and_count(monkeypatch, tmp_path):
    desc = namedtuple("Desc", "num_reqs num_tokens")

    class Manager:
        def __init__(self):
            self.graphs = {}
            self.pool = (0, 1)
            self.vllm_config = NS(use_cumem_cudagraph_pool=False)
            self._capture_mem_samples = None

        def capture(self):
            for n in reversed(gm.FOUR):
                self._capture_mem_samples.append(10*n)
                self.graphs[desc(n, 8*n)] = object()

    class Runner:
        model_memory_usage = 100

        def capture_model(self, *, profile_only=False):
            if profile_only:
                assert Manager.capture is unpatched
                return 123
            self.cudagraph_manager = Manager()
            self.cudagraph_manager.capture()
            Manager().capture()
            return 400

    class Worker:
        model_runner = Runner()
        requested_memory = 1000
        available_kv_cache_memory_bytes = 696
        cudagraph_memory_estimate = 360
        peak_activation_memory = 375

        def _compile_or_warm_up_model(self):
            self.model_runner.capture_model()
            return "ok"

    unpatched = Manager.capture
    cuda = NS(synchronize=lambda: None, mem_get_info=lambda: (500, 1000),
              memory_allocated=lambda: 100, memory_reserved=lambda: 200)
    for key, value in {"torch": NS(cuda=cuda),
                       "vllm.v1.worker.gpu.cudagraph_utils": NS(CudaGraphManager=Manager),
                       "vllm.v1.worker.gpu.model_runner": NS(GPUModelRunner=Runner),
                       "vllm.v1.worker.gpu_worker": NS(Worker=Worker)}.items():
        monkeypatch.setitem(sys.modules, key, value)
    gm.install_graph_probe(tmp_path)
    worker = Worker()
    assert worker.model_runner.capture_model(profile_only=True) == 123
    assert worker._compile_or_warm_up_model() == "ok"
    assert Manager.capture is unpatched
    assert worker.model_runner.cudagraph_manager._capture_mem_samples is None
    row = read(tmp_path/"graph-memory.json")
    assert dict(row, peak_bytes=980, kv_tokens=8996) == fixture("four")


def test_queue_binds_probe_to_payload(tmp_path, monkeypatch):
    parent = graph_next.mini_next
    folder = tmp_path/graph_next.PREP/"candidate"
    folder.mkdir(parents=True)
    inputs = tmp_path/parent.INPUTS
    inputs.parent.mkdir(parents=True)
    inputs.write_bytes(b"inputs")
    src = tmp_path/"scripts/mi210/graph_memory.py"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"graph_memory.py")
    paths = {"inputs.private.json": inputs}
    for name in ("mini.zip", "protect.py", "supervise.py", "evidence.py", "graph_memory.py"):
        paths[name] = folder/name
        paths[name].write_text(name)
    monkeypatch.setattr(parent, "queue", lambda root: dict(
        execution_authorized=False, packages=dict(drafttail1=dict(sha256=sha(paths["mini.zip"])))))
    with ZipFile(folder/"payload.zip", "w") as z:
        for name, path in paths.items():
            z.write(path, name)
    save(folder/"sealed.json", dict(payload=sha(folder/"payload.zip"),
                                    files={k: sha(v) for k, v in paths.items()}))
    index = folder.with_name("candidate-sha256.json")
    save(index, {p.name: sha(p) for p in folder.iterdir()})
    monkeypatch.setattr(graph_next, "INDEX", sha(index))
    queue = graph_next.queue(tmp_path)
    assert queue["execution_authorized"] is False
    assert queue["graph_memory"]["within_job_budget"] is True
    assert len(queue["graph_memory"]["cases"]) == 8
    src.write_text("stale")
    with pytest.raises(ValueError, match="source drift"):
        graph_next.queue(tmp_path)
    paths["supervise.py"].write_text("stale")
    with pytest.raises(ValueError, match="launcher file"):
        graph_next.queue(tmp_path)
