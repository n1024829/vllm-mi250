"""Check the dedicated decode profiler window with a synthetic server only."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
import runpy

import pytest

from cdna2 import dspark, serve, spec_bench as bench
from cdna2.io import append, read, rows, save

prom = runpy.run_path(str(Path(__file__).parents[3] / "scripts/dspark-rehearse.py"))["prom"]


def trial(method):
    return dict(method=method, mode="decode-graph", draft_evidence_version=2, build_sha256="synthetic")


@pytest.fixture
def engine(tmp_path, monkeypatch):
    out = tmp_path / "engine"
    log = out / "logs/server.log"
    events = []
    drains = []
    requests = []

    @contextmanager
    def server(config, directory, **options):
        events.append(options)
        method = config["method"]
        log.parent.mkdir()
        log.write_bytes("Synthetic start ·\n".encode())
        if method == "dspark":
            save(directory / "draft.json", dspark.expected_dispatch())
        append(directory / "hbm.jsonl", dict(hbm_devices=[dict(bus="fixture", used_bytes=2)]))
        yield dict(method=method, mode_requested=config["mode"], prefix_cache=False, workers=[dict(method=method)])

    def stream(tokens, length, name):
        events.append(name)
        requests.append(name)
        return dict(status="pass", done=True, prompt_token_ids=tokens, input_tokens=len(tokens),
                    output_token_ids=[7] * length, output_tokens=length, finish_reason="length",
                    token_events=length, first_event_tokens=1, error=None,
                    start=0, first=1, last=128, end=129, ttft_s=1, tpot_s=1)

    def drain():
        events.append("drain")
        n = len(requests) - sum(drains)
        drains.append(n)
        width, steps = (8, 32) if (out / "draft.json").exists() else (1, 127)
        with log.open("ab") as f:
            f.write(f"| {width} | {width} | 0 | FULL | {n * steps} |\n".encode())

    def scrape(directory, name, speculative):
        events.append(name)
        text = prom(len(requests), speculative)
        (directory / f"{name}.prom").write_text(text)
        return bench.metrics(text, speculative)

    def verify(directory, start, mode, blocks, warmups, steps, width, *, version):
        assert start == read(directory / "dispatch.json")["start_id"]
        assert (mode, blocks, warmups, steps, width, version) == ("decode-graph", 5, 3, 160, 8, 2)
        return dict(version=version)

    monkeypatch.setattr(bench, "memory", lambda directory: nullcontext())
    monkeypatch.setattr(serve, "serving", server)
    monkeypatch.setattr(serve, "call", lambda path, data, **kw: events.append((path, data, kw)))
    monkeypatch.setattr(serve, "prompt_tokens", lambda text: [9])
    monkeypatch.setattr(serve, "stream_request", stream)
    monkeypatch.setattr(bench, "probes", lambda directory: events.append("probes"))
    monkeypatch.setattr(bench, "drain_graph_stats", drain)
    monkeypatch.setattr(bench, "scrape", scrape)
    monkeypatch.setattr(bench.dspark_observe, "wait_for_returns", lambda directory, phase: events.append(phase))
    monkeypatch.setattr(bench.draft_evidence, "verify_versioned", verify)
    return out, events, drains


START = ("/start_profile", {"profile_prefix": "decode", "delay_iterations": 3}, {})
STOP = ("/stop_profile", {}, {"timeout": 300})


@pytest.mark.parametrize("method", ["none", "dspark"])
@pytest.mark.parametrize("capture", [False, True])
def test_trace_window_isolated_from_full_benchmark(engine, method, capture):
    out, events, drains = engine
    options = {"profile_decode": True} if capture else {}
    result = bench.measure(trial(method), out, 0, 5, False, **options)
    assert events[0] == (dict(engine=0, profile=True) if capture else dict(engine=0))
    assert events[1] == "probes"
    assert drains == ([3, 4, 1] if capture else [3, 5])
    assert [r["block"] for r in rows(out / "warmups.jsonl")] == [-3, -2, -1]
    assert [r["block"] for r in rows(out / "requests.jsonl")] == list(range(5))
    assert result["counters"] == read(out / "counters.json")
    assert result["counters"]["decode_count"] == 5
    spec = method == "dspark"
    if spec:
        assert read(out / "draft-verification.json") == {"version": 2}
    width, steps = (8, 32) if spec else (1, 127)
    graph = read(out / "graphs.json")
    assert graph["full_counts"] == {str(width): 5 * steps}
    assert [e for e in events if isinstance(e, tuple)] == ([START, STOP] if capture else [])
    if not capture:
        assert not (out / "capture.json").exists() and not (out / "trace-before.prom").exists()
        return
    assert events[events.index(START) - 2:] == [
        "drain", "trace-before", START, "0-4", *(["measured-4"] if spec else []), STOP, "after", "drain",
    ]
    lines = (out / "logs/server.log").read_bytes().splitlines(keepends=True)
    assert graph["log_offset"] == len(b"".join(lines[:2]))
    assert read(out / "capture.json") == dict(block=4, log_offset=len(b"".join(lines[:3])), delay_iterations=3)
    snapshots = [bench.metrics((out / f"{name}.prom").read_text(), spec) for name in ("trace-before", "after")]
    assert bench.delta(*snapshots, 1, spec)["decode_count"] == 1


@pytest.mark.parametrize("failure", ["request", "returns"])
def test_capture_stops_on_request_or_inflight_failure(engine, monkeypatch, failure):
    out, events, _ = engine
    owner, name, target = ((serve, "stream_request", "0-4") if failure == "request"
                           else (bench.dspark_observe, "wait_for_returns", "measured-4"))
    original = getattr(owner, name)

    def fail(*args):
        if args[-1] == target:
            raise TimeoutError("interrupted")
        return original(*args)

    monkeypatch.setattr(owner, name, fail)
    with pytest.raises(TimeoutError, match="interrupted"):
        bench.measure(trial("dspark"), out, 0, 5, False, profile_decode=True)
    assert events.count(START) == events.count(STOP) == 1 and events[-1] == STOP
    assert not (out / "counters.json").exists()


@pytest.mark.parametrize("changes,index,blocks,smoke", [
    ({"method": "dflash2"}, 0, 5, False), ({"mode": "eager"}, 0, 5, False),
    ({"draft_evidence_version": 1}, 0, 5, False), ({"draft_evidence_version": 3}, 0, 5, False),
    ({}, 1, 5, False), ({}, 0, 4, False), ({}, 0, 5, True), ({}, False, 5, False),
])
def test_reject_nonstandard_capture_before_startup(engine, changes, index, blocks, smoke):
    out, events, _ = engine
    with pytest.raises(ValueError, match="Decode capture"):
        bench.measure(dict(trial("none"), **changes), out, index, blocks, smoke, profile_decode=True)
    assert not events and not out.exists()
