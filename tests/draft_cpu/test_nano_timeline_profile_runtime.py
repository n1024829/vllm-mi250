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
        NS(
            sampling=lambda cap, **kwargs: NS(
                max_tokens=cap,
                stop_token_ids=[] if kwargs.get("ignore_eos") else [2],
                **kwargs,
            )
        ),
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
            self.params = None

        def add_request(self, tag, inputs, params):
            self.tag = tag
            self.prompt = list(inputs["prompt_token_ids"])
            self.params = params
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

    def fake_capture(profiler, torch, engine_obj, state, *, host_label, trace=True):
        assert trace is True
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
    assert summary["first_decode"]["kernel_sequence"] == [
        ["ordered_mv", "projections"],
        ["_expert_four", "mxfp4_experts"],
    ]
    assert summary["steady_state"]["sequence_aligned"] is True
    assert summary["steady_state"]["mapping_source"] == "capture-sequence"
    assert summary["steady_state"]["components"]["projections"]["launches"] == 1
    assert engine.params.max_tokens == 16
    assert engine.params.ignore_eos is True
    assert summary["profile_settings"] == {
        "prompt_length": 6,
        "context_limit": 4096,
        "context_remaining": 4090,
        "requested_max_tokens": 16,
        "max_tokens": 16,
        "budget": 16,
        "ignore_eos": True,
        "scored": False,
        "stop_token_ids": [],
    }
    assert summary["progress"] == {
        "prefill_chunks": 1,
        "prefill_tokens": 0,
        "tokens_generated": 4,
        "decode_tokens": 4,
        "steps": 4,
        "first_decode_step": 0,
        "steady_state_step": 2,
        "followup_step": 3,
    }
    assert summary["outcome"] == {
        "finished": False,
        "finish_reason": None,
        "aborted": True,
        "abort_steps": 0,
        "active_after_cleanup": False,
    }
    assert summary["graph_capture"]["steps"][0]["replay_delta"] == 1
    assert engine.aborts and not engine.active
    payload["events"] = decode_events(annotated=True)


def test_profile_decode_clamps_context_budget_and_records_sampling(monkeypatch):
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

    for length, expected_budget in ((4088, 8), (3968, 16)):
        prompt = [1] + [2] * (length - 1)
        graph = Graph()
        target = NS(decode_graph=graph)
        chunks = list(pp.chunks(length))

        class Engine:
            def __init__(self):
                self.active = False
                self.chunk = 0
                self.params = None
                self.aborts = []

            def add_request(self, tag, inputs, params):
                self.tag = tag
                self.prompt = list(inputs["prompt_token_ids"])
                self.params = params
                self.active = True

            def has_unfinished_requests(self):
                return self.active

            def abort_request(self, ids):
                self.aborts.append(list(ids))
                self.active = False

            def step(self):
                if self.chunk < len(chunks):
                    size = chunks[self.chunk]
                    self.chunk += 1
                    nano_model.target(None, [0] * size, None, None)
                    return []
                raise AssertionError("unexpected prefill step")

        engine = Engine()
        script = [
            ([100], 1, 0, [], True),
            ([100, 101], 1, 1, [0.01], False),
            ([100, 101, 102], 0, 1, [], False),
            ([100, 101, 102, 103], 0, 1, [], False),
        ]
        calls = []

        def fake_capture(profiler, torch, engine_obj, state, *, host_label, trace=True):
            assert trace is True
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
        assert summary["available"] is True
        assert engine.params.max_tokens == expected_budget
        assert engine.params.ignore_eos is True
        assert engine.params.stop_token_ids == []
        settings = summary["profile_settings"]
        assert settings["prompt_length"] == length
        assert settings["context_limit"] == 4096
        assert settings["context_remaining"] == 4096 - length
        assert settings["requested_max_tokens"] == 16
        assert settings["max_tokens"] == settings["budget"] == expected_budget
        assert settings["ignore_eos"] is True and settings["stop_token_ids"] == []
        assert summary["progress"]["prefill_chunks"] == len(chunks)
        assert summary["progress"]["tokens_generated"] == 4
        assert summary["progress"]["decode_tokens"] == 4
        assert summary["outcome"]["aborted"] is True
        assert summary["outcome"]["active_after_cleanup"] is False
        assert engine.aborts and not engine.active
        tp.validate_graph_capture(summary["graph_capture"])


def test_capture_profile_step_trace_false_never_uses_profiler(monkeypatch):
    from vllm_cdna2.models.mistral5_nano import performance

    entered = []

    @contextlib.contextmanager
    def fake_capture_times(torch_obj, samples):
        entered.append(True)
        try:
            yield
        finally:
            samples.append(0.25)

    monkeypatch.setattr(performance, "capture_times", fake_capture_times)
    rows = [NS(token_ids=[1])]
    engine = NS(step=lambda: rows)
    fake_torch = NS(cuda=NS(synchronize=lambda: None))

    class ForbiddenProfiler:
        def __getattr__(self, name):
            raise AssertionError(f"profiler used during capture: {name}")

    result, captures, raw = tp._capture_profile_step(
        ForbiddenProfiler(), fake_torch, engine, {}, host_label=tp.STEP_LABEL, trace=False
    )
    assert result is rows and captures == [0.25] and raw is None
    assert entered == [True]


def test_profile_decode_does_not_trace_capture_pending_step(monkeypatch):
    payload = {"events": decode_events(annotated=True)}
    install_fake_profiler(monkeypatch, payload)

    @contextlib.contextmanager
    def fake_annotated(state):
        yield

    monkeypatch.setattr(tp, "_annotated", fake_annotated)
    monkeypatch.setattr(nano_model, "target", lambda w, emb, lookup, reduce: None)

    class Replay:
        def __init__(self):
            self.stream = None
            self.graph = None

    class Graph:
        def __init__(self):
            self.failed = False
            self.owner = object()
            self.replay_count = 0
            self.body = Replay()
            self.head = Replay()

        def invalidate(self):
            self.owner = None
            self.replay_count = 0
            self.body = Replay()
            self.head = Replay()

    graph = Graph()
    target = NS(decode_graph=graph)
    prompt = [1, 2, 3, 4, 5, 6]

    class Engine:
        def __init__(self):
            self.active = False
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
            nano_model.target(None, [0] * 6, None, None)
            return []

    engine = Engine()
    script = [
        ([100], 1, 0, [], True),
        ([100, 101], 1, 1, [0.02], False),
        ([100, 101, 102], 0, 1, [], False),
        ([100, 101, 102, 103], 0, 1, [], False),
    ]
    traces = []

    def fake_capture(profiler, torch, engine_obj, state, *, host_label, trace=True):
        index = len(traces)
        traces.append(trace)
        tokens, body_calls, replay_delta, captures, annotated = script[index]
        if body_calls:
            state["body_calls"].append(1)
        graph.replay_count += replay_delta
        if index == 0:
            graph.body.stream = object()
            graph.head.stream = object()
        elif index == 1:
            assert trace is False
            graph.body.graph = object()
            graph.head.graph = object()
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
        raw = None if not trace else json.dumps({"traceEvents": events}).encode()
        return rows, captures, raw

    monkeypatch.setattr(tp, "_capture_profile_step", fake_capture)
    summary = tp.profile_decode(engine, target, lambda: None, "decode-tag", prompt, max_tokens=16)
    assert summary["available"] is True
    assert traces == [True, False, True, True]
    assert summary["graph_capture"]["captures"] == 1
    assert summary["graph_capture"]["host_seconds"] == [0.02]
    assert summary["graph_capture"]["steps"] == [
        {
            "step": 1,
            "seconds": [0.02],
            "replay_delta": 1,
            "body_calls": 1,
            "token_progress": 1,
        }
    ]
    assert summary["first_decode"]["trace_sha256"] != summary["steady_state"]["trace_sha256"]
    assert summary["first_decode"]["kernel_mapping"] == {
        "ordered_mv": "projections",
        "_expert_four": "mxfp4_experts",
    }
    assert summary["steady_state"]["components"]["projections"]["launches"] == 1
    assert summary["progress"]["steps"] == 4
    assert summary["progress"]["first_decode_step"] == 0
    assert summary["progress"]["steady_state_step"] == 2
    assert summary["progress"]["followup_step"] == 3
    tp.validate_graph_capture(summary["graph_capture"])
    assert engine.aborts and not engine.active


def test_profile_decode_fails_closed_if_request_ends_at_steady(monkeypatch):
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
            nano_model.target(None, [0] * 6, None, None)
            return []

    engine = Engine()
    script = [
        ([100], 1, 0, [], True),
        ([100, 101], 1, 1, [0.01], False),
        ([100, 101, 102], 0, 1, [], False),
    ]
    calls = []

    def fake_capture(profiler, torch, engine_obj, state, *, host_label, trace=True):
        index = len(calls)
        calls.append(host_label)
        tokens, body_calls, replay_delta, captures, annotated = script[index]
        if body_calls:
            state["body_calls"].append(1)
        graph.replay_count += replay_delta
        events = decode_events(annotated=annotated)
        payload["events"] = events
        finished = index == 2
        if finished:
            engine_obj.active = False
        rows = [
            NS(
                request_id=engine_obj.tag,
                prompt_token_ids=engine_obj.prompt,
                finished=finished,
                outputs=[NS(token_ids=tokens, finish_reason="length" if finished else None)],
            )
        ]
        return rows, captures, json.dumps({"traceEvents": events}).encode()

    monkeypatch.setattr(tp, "_capture_profile_step", fake_capture)
    summary = tp.profile_decode(engine, target, lambda: None, "decode-tag", prompt, max_tokens=16)
    assert summary["available"] is False
    assert set(summary) == {"available", "reason"}
    assert "post-steady" in summary["reason"] or "follow-up" in summary["reason"]
    assert not engine.active


def test_annotation_contexts_wrap_wide_residual_aliases():
    from vllm_cdna2.models.mistral5_nano import candidate
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    assert candidate.Ordered.wide_read is Tables.read
    assert candidate.Ordered.wide_write is Tables.write

    class RecordingProfiler:
        def __init__(self):
            self.labels = []

        def record_function(self, name):
            self.labels.append(name)
            return contextlib.nullcontext()

    for prefill in (False, True):
        profiler = RecordingProfiler()
        state = {"profiler": profiler, "prefill": prefill}
        if prefill:
            state.update(info=pp.expected(6), rows=[], chunk=None)
        else:
            state["body_calls"] = []
        with tp._annotated(state):
            for owner, name in (
                (Tables, "read"),
                (Tables, "write"),
                (candidate.Ordered, "wide_read"),
                (candidate.Ordered, "wide_write"),
            ):
                profiler.labels.clear()
                try:
                    getattr(owner, name)(object(), None, None, None, None, None)
                except Exception:
                    pass
                assert "nano/component/conv_rms" in profiler.labels, (prefill, name, profiler.labels)


def test_check_target_requires_explicit_off_selectors(monkeypatch):
    from scripts import nano_profiling as np
    from vllm_cdna2.models.mistral5_nano import candidate, layout
    from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

    monkeypatch.setenv(candidate.PREFILL_KERNEL, "off")
    monkeypatch.setattr(candidate, "prefill_enabled", lambda: True)
    monkeypatch.setattr(layout, "petit_tiles", lambda *, candidate, draft: (0, 0))
    monkeypatch.setattr(layout, "single_widths", lambda tiles: None)
    monkeypatch.setattr(candidate, "expert_options", lambda: (16, False))
    monkeypatch.setattr(candidate, "fusion_options", lambda: (False, False))
    monkeypatch.setattr(candidate, "experiment_options", lambda: (False,))
    monkeypatch.setattr(candidate, "mxfp4_options", lambda: False)
    ordered = object.__new__(candidate.Ordered)
    ordered.prefill, ordered.prefill_kernel, ordered.mv_tile = True, "off", 1
    ordered.experiments = None
    target = NS(
        candidate=True,
        tp=1,
        draft=False,
        prefill=True,
        vocab_head_mode="off",
        decode_graph=DecodeGraph(),
        model=NS(ordered=ordered, serial_projections=True, observer=None, prefill_kernel="off"),
    )
    config = np.arm_config("control-1")
    np._check_target(target, "control-1", config)
    target.vocab_head_mode = "cached_fp32"
    try:
        np._check_target(target, "control-1", config)
    except ValueError as exc:
        assert "Vocabulary head" in str(exc)
    else:
        raise AssertionError("active vocabulary head accepted")
    target.vocab_head_mode = "off"
    target.finalist_plan = object()
    try:
        np._check_target(target, "control-1", config)
    except ValueError as exc:
        assert "Finalist plan" in str(exc)
    else:
        raise AssertionError("active finalist plan accepted")
    del target.finalist_plan
    ordered.finalist = object()
    try:
        np._check_target(target, "control-1", config)
    except ValueError as exc:
        assert "Finalist dispatch" in str(exc)
    else:
        raise AssertionError("active finalist dispatch accepted")


def test_check_target_accepts_warmed_fusion_and_reset_normalizes(monkeypatch):
    from scripts import nano_profiling as np
    from vllm_cdna2.models.mistral5_nano import candidate, layout
    from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

    monkeypatch.setenv(candidate.PREFILL_KERNEL, "off")
    monkeypatch.setattr(candidate, "prefill_enabled", lambda: True)
    monkeypatch.setattr(layout, "petit_tiles", lambda *, candidate, draft: (0, 0))
    monkeypatch.setattr(layout, "single_widths", lambda tiles: None)
    monkeypatch.setattr(candidate, "expert_options", lambda: (16, False))
    monkeypatch.setattr(candidate, "fusion_options", lambda: (True, True))
    monkeypatch.setattr(candidate, "experiment_options", lambda: (False,))
    monkeypatch.setattr(candidate, "mxfp4_options", lambda: False)

    def make_target(dispatch):
        ordered = object.__new__(candidate.Ordered)
        ordered.prefill, ordered.prefill_kernel, ordered.mv_tile = True, "off", 1
        ordered.experiments = None
        ordered.prefill_count = 40
        ordered.fusion = dispatch
        graph = DecodeGraph()
        graph.owner = NS(synchronize=lambda: None)
        graph.replay_count = 5
        target = NS(
            candidate=True,
            tp=1,
            draft=False,
            prefill=True,
            vocab_head_mode="off",
            decode_graph=graph,
            model=NS(ordered=ordered, serial_projections=True, observer=None, prefill_kernel="off"),
        )
        return target, ordered, graph

    fresh_fusion_receipt = {
        "conv": True,
        "rms": True,
        "expected": {"conv": 32, "rms": 32},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"conv": 0, "rms": 0},
        "active": False,
        "failed": False,
    }
    dispatch = candidate.FusionDispatch(conv=True, rms=True)

    def body():
        for _ in range(32):
            dispatch.note("conv")
        for _ in range(32):
            dispatch.note("rms")

    dispatch.forward(body, capture=False)
    dispatch.forward(body, capture=True)
    dispatch.note_replays(5)
    assert dispatch.receipt()["warmups"] == dispatch.receipt()["captures"] == 1
    assert dispatch.receipt()["replays"] == 5
    assert dispatch.receipt()["calls"] == {"conv": 32, "rms": 32}
    target, ordered, graph = make_target(dispatch)
    config = np.arm_config("candidate-1")
    np._check_target(target, "candidate-1", config)
    np.reset_dispatch_state(target)
    assert ordered.prefill_count == 0
    assert graph.owner is None and graph.replay_count == 0 and graph.failed is False
    fresh = dispatch.receipt()
    assert fresh == {
        "conv": True,
        "rms": True,
        "expected": {"conv": 32, "rms": 32},
        "warmups": 0,
        "captures": 0,
        "replays": 0,
        "calls": {"conv": 0, "rms": 0},
        "active": False,
        "failed": False,
    }
    snapshot = np.snapshot(target)
    assert snapshot["graph_replays"] == snapshot["prefill_count"] == 0
    assert snapshot["fusion"] == fresh

    def limb(dispatch, capture):
        return dispatch.forward(
            lambda: [dispatch.note("conv") for _ in range(32)] + [dispatch.note("rms") for _ in range(32)],
            capture=capture,
        )

    partial = candidate.FusionDispatch(conv=True, rms=True)
    limb(partial, False)
    assert partial.receipt()["warmups"] == 1
    assert partial.receipt()["captures"] == partial.receipt()["replays"] == 0
    assert partial.receipt()["calls"] == {"conv": 32, "rms": 32}
    target, ordered, graph = make_target(partial)
    np._check_target(target, "candidate-1", config)
    np.reset_dispatch_state(target)
    assert ordered.prefill_count == 0 and graph.replay_count == 0 and graph.owner is None
    assert partial.receipt() == fresh_fusion_receipt
    assert np.snapshot(target)["fusion"] == fresh_fusion_receipt

    capture_only = candidate.FusionDispatch(conv=True, rms=True)
    limb(capture_only, True)
    target, ordered, graph = make_target(capture_only)
    try:
        np._check_target(target, "candidate-1", config)
    except ValueError as exc:
        assert "warmup/capture" in str(exc)
    else:
        raise AssertionError("capture without warmup accepted")
    try:
        np.reset_dispatch_state(target)
    except ValueError as exc:
        assert "warmup/capture" in str(exc)
    else:
        raise AssertionError("capture without warmup reset accepted")

    partial_replays = candidate.FusionDispatch(conv=True, rms=True)
    limb(partial_replays, False)
    partial_replays.note_replays(1)
    target, ordered, graph = make_target(partial_replays)
    try:
        np._check_target(target, "candidate-1", config)
    except ValueError as exc:
        assert "replays" in str(exc)
    else:
        raise AssertionError("partial warmup with replays accepted")
    try:
        np.reset_dispatch_state(target)
    except ValueError as exc:
        assert "replays" in str(exc)
    else:
        raise AssertionError("partial warmup with replays reset accepted")

    class IncompleteFusion(candidate.FusionDispatch):
        def receipt(self):
            receipt = super().receipt()
            receipt["calls"] = {"conv": 31, "rms": 32}
            return receipt

    incomplete = IncompleteFusion(conv=True, rms=True)
    limb(incomplete, False)
    target, ordered, graph = make_target(incomplete)
    try:
        np._check_target(target, "candidate-1", config)
    except ValueError as exc:
        assert "Incomplete fusion call counts" in str(exc)
    else:
        raise AssertionError("incomplete fusion calls accepted")
    try:
        np.reset_dispatch_state(target)
    except ValueError as exc:
        assert "Incomplete fusion call counts" in str(exc)
    else:
        raise AssertionError("incomplete fusion calls reset accepted")

    failed = candidate.FusionDispatch(conv=True, rms=True)
    try:
        failed.forward(lambda: None, capture=False)
    except ValueError:
        pass
    target, ordered, graph = make_target(failed)
    try:
        np._check_target(target, "candidate-1", config)
    except ValueError as exc:
        assert "Fusion dispatch failed" in str(exc)
    else:
        raise AssertionError("failed fusion accepted")
    try:
        np.reset_dispatch_state(target)
    except ValueError as exc:
        assert "Fusion dispatch failed" in str(exc)
    else:
        raise AssertionError("failed fusion reset accepted")
    assert not hasattr(ordered, "conv_count")


def test_profile_decode_fails_closed_on_kernel_sequence_mismatch(monkeypatch):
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
            nano_model.target(None, [0] * 6, None, None)
            return []

    engine = Engine()
    script = [
        ([100], 1, 0, [], True),
        ([100, 101], 1, 1, [0.01], False),
        ([100, 101, 102], 0, 1, [], False),
    ]
    calls = []

    def fake_capture(profiler, torch, engine_obj, state, *, host_label, trace=True):
        index = len(calls)
        calls.append(host_label)
        tokens, body_calls, replay_delta, captures, annotated = script[index]
        if body_calls:
            state["body_calls"].append(1)
        graph.replay_count += replay_delta
        events = decode_events(annotated=annotated)
        if index == 2:
            for row in events:
                if row.get("cat") == "kernel" and row["name"] == "ordered_mv":
                    row["name"] = "_expert_four"
                elif row.get("cat") == "kernel" and row["name"] == "_expert_four":
                    row["name"] = "ordered_mv"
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
    assert summary["available"] is False
    assert summary["diagnostic_only"] and summary["excluded_from_timing"]
    replay = summary["unaligned_replay"]
    assert replay["kernel_count"] == 2
    assert replay["replay_delta"] == replay["step_progress_tokens"] == 1
    assert replay["summed_us"] == replay["busy_us"] == 30
    assert "components" not in replay and "steady_state" not in summary
    assert replay["top_kernels"][0] == {"kernel": "_expert_four", "summed_us": 20, "launches": 1}
    assert "Kernel sequence mismatch" in summary["reason"]
    assert engine.aborts and not engine.active


def test_profiling_prefill_selector():
    import os
    from unittest.mock import patch

    from scripts import nano_profiling as profiling
    from vllm_cdna2.models.mistral5_nano import candidate

    for source in ({}, {candidate.PREFILL_KERNEL: "off"}, {candidate.PREFILL_KERNEL: "wide16_expert128"}):
        resolved = {}
        for arm in profiling.ARMS:
            env = profiling.arm_environment(source, arm)
            with patch.dict(os.environ, env, clear=True):
                resolved[arm] = candidate.prefill_kernel(True, (0, 0), None, 16, False)
        assert resolved == dict.fromkeys(profiling.ARMS, "off")


def test_profiling_prefill_selector_checks_constructed_target():
    import os
    from unittest.mock import patch

    import pytest

    from scripts import nano_profiling as profiling
    from vllm_cdna2.models.mistral5_nano import candidate
    from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

    arm = "control-1"
    config = profiling.arm_config(arm)
    ops = candidate.Ordered.__new__(candidate.Ordered)
    ops.prefill, ops.prefill_kernel, ops.mv_tile = True, "off", 1
    bank = NS(ordered=ops, observer=None, serial_projections=True, prefill_kernel="off")
    target = NS(
        candidate=True,
        tp=1,
        draft=False,
        model=bank,
        prefill=True,
        decode_graph=DecodeGraph(),
        vocab_head_mode="off",
    )
    with patch.dict(os.environ, profiling.arm_environment({}, arm), clear=True):
        profiling._check_target(target, arm, config)
        for obj, attr, wrong in (
            (ops, "mv_tile", 16),
            (ops, "prefill_kernel", "expert128"),
            (bank, "prefill_kernel", "wide16_expert128"),
        ):
            with patch.object(obj, attr, wrong), pytest.raises(ValueError, match="untiled ordered prefill"):
                profiling._check_target(target, arm, config)
