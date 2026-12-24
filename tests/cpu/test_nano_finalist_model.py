from types import SimpleNamespace as NS

import pytest

from scripts.nano_inputs import INPUTS
from vllm_cdna2.io import read
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano import run_finalist_model as runner


def select(name="c1", **patch):
    args = dict(c4=name.startswith("c4"), graph=True, prefill=True, fusion="off")
    return fm.select(name, **{**args, **patch})


@pytest.mark.parametrize("patch", [dict(c4=True), dict(graph=False), dict(prefill=False), dict(fusion="on")])
def test_explicit_only(patch):
    assert select("off", **patch) is None
    with pytest.raises(ValueError):
        select(**patch)
    with pytest.raises(ValueError):
        select("c4")


def test_model_screen_pins_report_and_search_tooling(monkeypatch):
    report = {"sources": {"models/mistral5_nano/search_compile.py": "0" * 64}}
    with pytest.raises(ValueError, match="model screen"):
        runner.model_schedule(report)
    monkeypatch.setattr(runner, "MODEL_SCREEN", runner.digest(report))
    with pytest.raises(ValueError, match="Screened source changed"):
        runner.model_schedule(report)


@pytest.mark.parametrize("name", fm.PLANS)
def test_frozen_plan_and_evidence(name, monkeypatch):
    plan = select(name)
    settings = {k: vars(plan.choice(k)).copy() for k in runner.finalists.OPS}
    monkeypatch.setattr(runner, "model_schedule", lambda _: dict(plans={plan.key: dict(settings=settings)}))
    receipt = dict(manifest="a" * 64, wheel="b" * 64, passed=True, rollback=True)
    capacity = dict(receipt, orders=[["serial", "concurrent"], ["concurrent", "serial"]])
    graph = dict(receipt, stages=["first", "reverse", "http-four", "restore", "http-two"])
    if plan.rows == 4:
        for bad in (
            None,
            dict(receipt, passed=False),
            dict(receipt, wheel=""),
            dict(receipt, rollback=False),
            dict(graph, wheel="c" * 64),
            dict(graph, manifest="d" * 64),
        ):
            with pytest.raises(ValueError):
                runner.admission(name, {}, capacity, bad)
    else:
        assert runner.admission(name, {}, None, None) == plan
    assert runner.admission(name, {}, capacity, graph) == plan
    settings["w1"]["tile"] = 8
    with pytest.raises(ValueError):
        runner.admission(name, {}, dict(receipt, orders=True), receipt)


def test_failed_capture_resets_activation():
    d = fm.Dispatch(select())

    def run():
        assert d.active
        d.calls.update(gdp=32, score=8, mix=8, w1=28, w2=28)
        return 4

    assert d.forward(run, capture=False) == 4
    with pytest.raises(ValueError):
        d.forward(lambda: None, capture=True)
    assert not d.active and not d.captures
    assert d.forward(run, capture=True) == 4 and d.captures == d.warmups == 1
    assert not d.active


@pytest.mark.parametrize("fault", ["route", "scores", "compiler", "replays", None])
def test_gate_before_timing_and_rollback(fault):
    plan = select("c4-wide")
    launches = []

    def launch(label, trace, selected):
        launches.append(label)
        fail = fault if selected else None
        if fail == "replays":
            runner.check_delta([0] * 4, [62, 62, 61, 1], selected=True, cold=True)
        return dict(
            name=plan.name if selected else "off",
            hardware="fake",
            compiler=fail == "compiler",
            dispatch=[True],
            routes=fail == "route",
            decisions=640,
            wide=dict(tokens=[1], finish="length", scores=[0.0]),
            boundary=dict(tokens=[1], finish="length", scores=[-float(fail == "scores")]),
            timing={"-".join(runner.FOUR): {}},
        )

    if fault:
        with pytest.raises(ValueError):
            runner.campaign(plan, launch)
        assert launches == ["parity-off", "parity-c4-wide"]
    else:
        result = runner.campaign(plan, launch)
        assert list(result)[2:] == ["AB-off", "AB-c4-wide", "BA-c4-wide", "BA-off"]


class Engine:
    def __init__(self, n, selected, fault):
        self.target = NS(
            tp=1,
            prefill=True,
            decode_graph=NS(max_rows=n, body_replays={n: 0}, head_replays={n: 0}),
            model=NS(ordered=NS(finalist=selected)),
        )
        self.llm_engine = self
        self.live = {}
        self.fault = fault
        self.n = n
        self.references = read(INPUTS / "reference.json")["cases"]

    def apply_model(self, fn):
        return (fn(self.target),)

    def add_request(self, key, prompt, params):
        self.live[key] = prompt["prompt_token_ids"]
        self.i = 0

    def has_unfinished_requests(self):
        return bool(self.live)

    def step(self):
        self.i += 1
        g = self.target.decode_graph
        d = self.target.model.ordered.finalist
        if self.i > 1 and (self.i > 2 or g.body_replays[self.n]):
            g.body_replays[self.n] += 1
            g.head_replays[self.n] += 1
            if d:
                d.replays += 1
                d.captures = 1 + int(self.fault == "recapture" and d.replays > 62)
        rows = []
        for key, prompt in list(self.live.items()):
            ref = self.references[key.split("-")[-1]]
            tokens = ref["tokens"][: self.i]
            if self.fault == "prefix" and self.i == 33:
                tokens[-1] += 1
            out = NS(
                token_ids=tokens,
                logprobs=[{k: NS(logprob=v)} for k, v in zip(tokens, ref["scores"])],
                finish_reason=ref["finish"],
            )
            rows.append(NS(request_id=key, prompt_token_ids=prompt, outputs=[out], finished=self.i == 64))
            if self.i == 64:
                del self.live[key]
        return rows[:-1] if self.fault == "missing" and self.i == 63 else rows


@pytest.mark.parametrize("name", fm.PLANS)
@pytest.mark.parametrize("fault", [None, "recapture", "prefix", "missing"])
def test_full_warm_workload(name, fault, monkeypatch):
    plan = select(name)
    engine = Engine(plan.rows, fm.Dispatch(plan), fault)
    monkeypatch.setattr(runner.nf, "clear_state", lambda *_: 72)
    monkeypatch.setattr(runner.worker, "sampling", lambda *_a, **_k: None)

    def run():
        return runner.run_engine(
            engine,
            plan,
            read(INPUTS / "original.json")["cases"],
            engine.references,
            trace=False,
            selected=True,
            sync=lambda: None,
        )

    if fault:
        with pytest.raises(ValueError):
            run()
    else:
        report = run()
        assert report["dispatch"][0]["finalist"] == 62
        assert report["dispatch"][-1]["finalist"] == 63
        for timing in report["timing"].values():
            assert timing["batch_tps"]["minimum"] > 0
            assert sum(k.endswith("_p95_s") for k in timing) == plan.rows
