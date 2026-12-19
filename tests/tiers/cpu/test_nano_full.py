"""Offline controls for stage 9. No GPU library or checkpoint needed."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from cdna2.io import save, sha
from scripts.mi210 import nano_full as full, component_study


def test_freeze_launcher(tmp_path):
    from zipfile import ZipFile
    from pathlib import Path
    from scripts.mi210.nano_package import freeze_launcher

    a, b = tmp_path/"a", tmp_path/"b"
    assert freeze_launcher(a) == freeze_launcher(b) == sha(a/"nano-launcher.zip")
    with ZipFile(a/"nano-launcher.zip") as z:
        assert len(z.namelist()) == 7
        assert "scripts/mi210/nano_rollback.py" in z.namelist()
        assert "scripts/mi210/nano_profile.py" in z.namelist()
        assert z.read("scripts/mi210/nano_full.py") == Path(full.__file__).read_bytes()
    with pytest.raises(FileExistsError):
        freeze_launcher(a)


def test_settings():
    for n in range(4):
        config = full.settings("/model", n)
        assert config["enforce_eager"] and config["max_model_len"] == 4096
        assert not config["enable_prefix_caching"] and config["tensor_parallel_size"] == 1
        assert config["max_num_seqs"] == 1 and not config["trust_remote_code"]
        if n:
            assert config["speculative_config"] == dict(method="cdna2_nano_mtp", num_speculative_tokens=n)
        else:
            assert "speculative_config" not in config
    for invalid in (-1, True, 4):
        with pytest.raises(ValueError):
            full.settings("/model", invalid)


def test_first_difference_never_scores_a_changed_prefix():
    from scripts.mi210.nano_compare import difference
    ref = dict(tokens=[4, 5, 6], scores=[-.5, -.5, -.1], finish="length")
    row = dict(tokens=[4, 7, 6], scores=[-.62, -6., -10.], finish="length")
    result = difference(ref, row)
    assert result["first_token_mismatch"] == dict(position=2, cpu=5, gpu=7)
    assert result["common_prefix"] == 1
    assert result["max_prefix_gap"] == pytest.approx(.12)
    assert result["over_limit"] == [1]
    shorter = dict(tokens=[4], scores=[-.5], finish="stop")
    assert difference(ref, shorter)["first_token_mismatch"]["gpu"] is None
    assert not difference(ref, shorter)["same_finish"]
    assert difference(ref, ref)["first_token_mismatch"] is None
    with pytest.raises(ValueError):
        difference(ref, dict(shorter, scores=[float("nan")]))


class Engine:
    def add_request(self, request_id, inputs, params):
        self.index = 0
        self.id = request_id
        self.prompt = inputs["prompt_token_ids"]

    def has_unfinished_requests(self):
        return self.index < 2

    def step(self):
        self.index += 1
        ids = [10, 11, 2][:1 if self.index == 1 else 3]
        out = NS(token_ids=ids, logprobs=[{i: NS(logprob=-.5)} for i in ids],
                 finish_reason="stop" if self.index==2 else None)
        return [NS(request_id=self.id, prompt_token_ids=self.prompt, outputs=[out], finished=self.index==2)]


def test_serial_reference_and_bad_results():
    engine = Engine()
    expected = {name: dict(tokens=[10,11,2], scores=[-.51]*3, finish="stop") for name in full.CASES}
    for _ in range(2):
        batch = {name: full.generate(engine, ids, name, None) for name, (_,ids) in full.CASES.items()}
        assert max(full.compare(batch, expected).values()) < .02
    for change in (dict(tokens=[10,12,2]), dict(scores=[-.5]*2), dict(scores=[-.5,-1.,-.5]),
                   dict(scores=[float("nan")]*3), dict(finish="length")):
        bad = deepcopy(batch)
        bad["code"].update(change)
        with pytest.raises(ValueError):
            full.compare(bad, expected)
    batch.pop("json")
    with pytest.raises(ValueError):
        full.compare(batch, expected)


def test_independent_only_after_explicit_review(tmp_path):
    path = tmp_path/"pause.json"
    row = dict(status="paused", scope="mini", synthetic=False, host_healthy_idle=True, evidence_sha256="b"*64)
    save(path, row)
    args = NS(mini=path, summary_sha256=sha(path))
    with pytest.raises(ValueError):
        component_study.parent_status(args)
    args.independent_after_mini_failure = True
    assert component_study.parent_status(args) == "paused"
    for flags in (dict(host_healthy_idle=False), dict(synthetic=True), dict(scope="host"), dict(status="failed")):
        save(path, dict(row, **flags))
        args.summary_sha256 = sha(path)
        with pytest.raises(ValueError):
            component_study.parent_status(args)


def test_trace_alignment():
    from nano.trace_compare import locate
    cpu = [[dict(layer=i, residual=["a", "b"], routes=[[3], [4]]) for i in range(44)] for _ in range(3)]
    gpu = deepcopy(cpu)
    gpu[0][1]["residual"][1] = "c"
    gpu[1][5]["routes"][0] = [7]
    gpu[2][0]["residual"] = []
    result = locate(cpu, gpu, [1, 2, 3], [1, 7, 3])
    assert result["compared"] == 2
    assert result["first"] == dict(residual=dict(decision=1, layer=1, input_row=1),
                                   routes=dict(decision=2, layer=5, input_row=0),
                                   token=dict(decision=2, cpu=2, gpu=7))
    with pytest.raises(ValueError, match="prefill width"):
        locate(cpu, gpu, [1, 2, 3], [1, 2, 3])
    gpu[0].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        locate(cpu, gpu, [1, 2, 3], [1, 2, 3])


def test_trace_distinguishes_changed_experts_and_permutations():
    from nano.trace_compare import locate
    cpu = [[dict(layer=i, routes=[[10,11],[8,9]]) for i in range(44)] for _ in range(2)]
    gpu = deepcopy(cpu)
    gpu[0][3]["routes"][0] = [11,10]
    gpu[0][7]["routes"][1] = [8,4]
    gpu[1][0]["routes"][1] = [8,0]
    result = locate(cpu,gpu,[3,4],[7,4])
    assert result["first"]["routes"]["layer"] == 3
    assert result["routing"] == dict(reordered=1, membership_changes=1, first_membership_change=dict(
        decision=1, layer=7, input_row=1, cpu_only=[9], gpu_only=[4]))
    gpu[0][7]["routes"][1] = [4,4]
    with pytest.raises(ValueError,match="Invalid route"):
        locate(cpu,gpu,[3,4],[7,4])


def test_precision_requires_diagnostic_trace():
    for serial, trace in [(False, False), (True, False), (False, True)]:
        with pytest.raises(ValueError, match="Precision diagnostic"):
            full.run(NS(serial_projections=serial, trace=trace, precise_bf16=True))


def test_launcher_end_to_end(monkeypatch, tmp_path):
    model = tmp_path/"model"
    model.mkdir()
    (model/"config.json").write_bytes(b"{}")
    (model/"part").write_bytes(b"abc")
    plan = dict(revision="dry", files={"part": dict(size=3, sha256=sha(model/"part"))})
    monkeypatch.setattr(full, "check_plan", lambda *_: plan)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    fixture = {k: dict(tokens=[2], scores=[-.5], finish="stop") for k in full.CASES}
    monkeypatch.setattr(full, "reference", lambda *_: fixture)
    def device(path, depth, expected, out, report):
        assert path == model and expected == fixture
        report["synthetic_test"] = True
    monkeypatch.setattr(full, "device", device)
    args = NS(model=model, plan=model/"config.json", mode="reference", depth=0, end=full.time.time()+7000,
              out=tmp_path/"reference", target=None)
    full.run(args)
    args.reference = args.out/"summary.json"
    args.sha256 = sha(args.reference)
    args.mode = "device"
    for depth in range(4):
        args.depth, args.out = depth, tmp_path/f"run-{depth}"
        full.run(args)
        if not depth:
            args.target = args.out/"summary.json"
            args.target_sha256 = sha(args.target)
    args.out, args.target_sha256 = tmp_path/"stale", "bad"
    with pytest.raises(ValueError, match="target receipt"):
        full.run(args)
    args.serial_projections = True
    args.target_sha256 = sha(args.target)
    args.out = tmp_path/"wrong-mode"
    with pytest.raises(ValueError, match="parity required"):
        full.run(args)
    args.trace, args.depth, args.out = True, 0, tmp_path/"diagnostic"
    full.run(args)
    args.target = args.out/"summary.json"
    args.target_sha256 = sha(args.target)
    args.depth, args.out = 1, tmp_path/"draft-after-trace"
    with pytest.raises(ValueError, match="Invalid parity mode"):
        full.run(args)
    args.trace = False
    with pytest.raises(ValueError, match="parity required"):
        full.run(args)
    args.end = full.time.time()+full.RESERVE
    with pytest.raises(ValueError, match="Insufficient"):
        full.run(args)
