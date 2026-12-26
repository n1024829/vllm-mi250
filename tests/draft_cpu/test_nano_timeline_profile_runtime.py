"""Runtime lifecycle checks for bounded prefill/decode timeline profiling helpers."""

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from vllm_cdna2.models.mistral5_nano import model as nano_model
from vllm_cdna2.models.mistral5_nano import prefill_profile as pp
from vllm_cdna2.models.mistral5_nano import timeline_profile as tp

PACKAGE = "vllm_cdna2.models.mistral5_nano."


def decode_events(*, annotated):
    rows = [
        {"ph": "X", "cat": "user_annotation", "name": tp.STEP_LABEL, "tid": 1, "ts": 0, "dur": 100},
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "launch",
            "tid": 1,
            "ts": 9,
            "dur": 1,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "hip_runtime",
            "name": "launch",
            "tid": 1,
            "ts": 39,
            "dur": 1,
            "args": {"correlation": 2},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ordered_mv",
            "tid": 9,
            "ts": 10,
            "dur": 20,
            "args": {"correlation": 1},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "_expert_four",
            "tid": 9,
            "ts": 40,
            "dur": 10,
            "args": {"correlation": 2},
        },
    ]
    if annotated:
        rows.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": tp.component_label("projections"),
                "tid": 1,
                "ts": 5,
                "dur": 30,
            }
        )
        rows.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": tp.component_label("mxfp4_experts"),
                "tid": 1,
                "ts": 35,
                "dur": 20,
            }
        )
    return rows


def prefill_events(length):
    rows = []
    ts = 1.0
    for chunk, _size in enumerate(pp.chunks(length)):
        start = ts
        for index, phase in enumerate(pp.PHASES):
            a = start + index * 3
            rows.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": pp.label(chunk, phase),
                    "tid": 7,
                    "ts": a,
                    "dur": 3.0 if phase != "target" else 15.0,
                }
            )
            corr = 100 * chunk + index
            rows.append(
                {
                    "ph": "X",
                    "cat": "hip_runtime",
                    "name": "launch",
                    "tid": 7,
                    "ts": a + 0.1,
                    "dur": 0.1,
                    "args": {"correlation": corr},
                }
            )
            rows.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": "ordered_mv" if phase == "target" else f"k-{phase}",
                    "tid": 9,
                    "ts": a + 0.2,
                    "dur": 0.5,
                    "args": {"correlation": corr},
                }
            )
        ts = start + 16
    rows.append(
        {"ph": "X", "cat": "user_annotation", "name": tp.PREFILL_STEP_LABEL, "tid": 7, "ts": 0, "dur": ts}
    )
    return rows


def install_fake_profiler(monkeypatch, payload):
    class FakeActivity:
        CPU = "cpu"
        CUDA = "cuda"

    paths = []

    class FakeProfile:
        def __init__(self, **kwargs):
            self.path = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def export_chrome_trace(self, path):
            self.path = Path(path)
            paths.append(self.path)
            self.path.write_text(json.dumps({"traceEvents": payload["events"]}))

    class FakeProfiler:
        ProfilerActivity = FakeActivity
        record_function = staticmethod(lambda _name: contextlib.nullcontext())

        @staticmethod
        def supported_activities():
            return [FakeActivity.CPU, FakeActivity.CUDA]

        @staticmethod
        def profile(**_kwargs):
            return FakeProfile()

    fake = FakeProfiler()
    import torch

    monkeypatch.setattr(torch, "profiler", fake)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        PACKAGE + "qualification_worker",
        NS(sampling=lambda cap, **kwargs: NS(max_tokens=cap)),
    )
    return paths


def test_profile_prefill_records_async_empty_steps_and_cleanup(monkeypatch):
    payload = {"events": prefill_events(6)}
    paths = install_fake_profiler(monkeypatch, payload)

    @contextlib.contextmanager
    def fake_annotated(state):
        state["rows"] = list(state["info"]["chunks"])
        yield

    monkeypatch.setattr(tp, "_annotated", fake_annotated)

    class Engine:
        def __init__(self, *, empty_prefix=1, fail=False):
            self.empty_prefix = empty_prefix
            self.fail = fail
            self.active = False
            self.steps = 0
            self.aborts = []

        def add_request(self, tag, inputs, params):
            self.tag = tag
            self.prompt = list(inputs["prompt_token_ids"])
            self.active = True

        def has_unfinished_requests(self):
            return self.active

        def abort_request(self, ids):
            self.aborts.append(list(ids))
            self.active = False

        def step(self):
            self.steps += 1
            if self.fail:
                raise RuntimeError("engine failed")
            if self.steps <= self.empty_prefix:
                return []
            self.active = False
            return [
                NS(
                    request_id=self.tag,
                    prompt_token_ids=self.prompt,
                    finished=True,
                    outputs=[NS(token_ids=[100])],
                )
            ]

    resets = []
    engine = Engine(empty_prefix=1)
    summary = tp.profile_prefill(engine, lambda: resets.append(1), "prefill-tag", [1, 2, 3, 4, 5, 6])
    assert resets and summary["available"] is True
    assert summary["mode"] == "prefill" and summary["prefill_empty_steps"] == 1
    assert (
        summary["chunk_count"] == 1 and summary["trace_bytes"] == paths[0].stat().st_size
        if paths[0].exists()
        else summary["trace_bytes"] > 0
    )
    assert paths and not paths[0].exists()
    tp.validate_summary(summary, mode="prefill")

    engine = Engine(empty_prefix=0, fail=True)
    summary = tp.profile_prefill(engine, lambda: None, "prefill-tag", [1, 2, 3, 4, 5, 6])
    assert summary["available"] is False and "engine failed" in summary["reason"]
    assert engine.aborts and not engine.active


def test_profile_decode_isolates_first_capture_and_steady_state(monkeypatch):
    payload = {"events": decode_events(annotated=True)}
    install_fake_profiler(monkeypatch, payload)

    @contextlib.contextmanager
    def fake_annotated(state):
        yield

    monkeypatch.setattr(tp, "_annotated", fake_annotated)
    monkeypatch.setattr(nano_model, "target", lambda w, emb, lookup, reduce: None)

    class Graph:
        def __init__(self):
            self.failed = False
            self.owner = object()
            self.replay_count = 0

        def invalidate(self):
            self.owner = None
            self.replay_count = 0

    graph = Graph()
    target = NS(decode_graph=graph)
    prompt = [1, 2, 3, 4, 5, 6]

    class Engine:
        def __init__(self):
            self.active = False
            self.chunk_calls = 0
            self.aborts = []

        def add_request(self, tag, inputs, params):
            self.tag = tag
            self.prompt = list(inputs["prompt_token_ids"])
            self.active = True

        def has_unfinished_requests(self):
            return self.active

        def abort_request(self, ids):
            self.aborts.append(list(ids))
            self.active = False

        def step(self):
            # Phase A prefill: one chunk invokes the observed target wrapper.
            self.chunk_calls += 1
            nano_model.target(None, [0] * len(self.prompt), None, None)
            return []

    engine = Engine()
    script = [
        # (tokens, body_calls, replay_delta, captures, annotated)
        ([100], 1, 0, [], True),
        ([100, 101], 1, 1, [0.01], False),
        ([100, 101, 102], 0, 1, [], False),
        ([100, 101, 102, 103], 0, 1, [], False),
    ]
    calls = []

    def fake_capture(profiler, torch, engine_obj, state, *, host_label, mapping=None):
        calls.append(host_label)
        tokens, body_calls, replay_delta, captures, annotated = script[len(calls) - 1]
        if body_calls:
            state["body_calls"].append(1)
        graph.replay_count += replay_delta
        events = decode_events(annotated=annotated)
        payload["events"] = events
        rows = [
            NS(
                request_id=engine_obj.tag,
                prompt_token_ids=engine_obj.prompt,
                finished=False,
                outputs=[NS(token_ids=tokens)],
            )
        ]
        return rows, captures, json.dumps({"traceEvents": events}).encode()

    monkeypatch.setattr(tp, "_capture_profile_step", fake_capture)
    summary = tp.profile_decode(engine, target, lambda: None, "decode-tag", prompt, max_tokens=16)
    assert summary["available"] is True and summary["verified_decode_step"] is True
    assert summary["verified_followup"] is True
    assert summary["graph_capture"]["captures"] == 1
    assert summary["graph_capture"]["host_seconds"] == [0.01]
    assert summary["graph_capture"]["total_ms"] == 10.0
    assert summary["first_decode"]["trace_sha256"] != summary["steady_state"]["trace_sha256"]
    assert summary["first_decode"]["kernel_mapping"] == {
        "ordered_mv": "projections",
        "_expert_four": "mxfp4_experts",
    }
    assert summary["steady_state"]["components"]["projections"]["launches"] == 1
    assert engine.aborts and not engine.active
    payload["events"] = decode_events(annotated=True)
