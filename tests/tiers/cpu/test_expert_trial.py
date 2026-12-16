"""The optional comparison can be planned and its rejection paths tested without a GPU."""
import ast
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest

from cdna2.backend import stock_sources
from cdna2.io import read
from cdna2.models import MINI, ROOT, models
from cdna2.runtime import runtime
from cdna2.stage import adapt_packed, projection_spec, tune_mini_experts
from scripts import expert_device as device, expert_trial as trial, mini_loader


def test_exact_sources(tmp_path):
    spec = projection_spec("lut-32x128+lut-32x64")
    original = adapt_packed(tune_mini_experts(stock_sources()["ops/cdna2.py"]), spec, 3)
    path = tmp_path / mini_loader.OPS
    path.parent.mkdir(parents=True)
    path.write_bytes(original.encode())
    for mode, source in trial.sources(tmp_path).items():
        assert sha256(source.encode()).hexdigest() == trial.PINS[mode]
        functions = [f.name for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)]
        assert "_grouped_mm_" + mode in functions and "_decode" in functions
        assert source.count("acc = tl.dot(a, tl.trans(w), acc)") == 1
    assert path.read_bytes() == original.encode()
    path.write_bytes(original.encode() + b" ")
    with pytest.raises(ValueError, match="Changed Mini"):
        trial.sources(tmp_path)


def test_matrix_and_baselines():
    cases = list(trial.matrix())
    assert len(cases) == 28
    assert sum(len(list(trial.pairs(case))) for case in cases) == 80
    assert sum(len(case["layers"]) * 3 * case["rows"] * 2304 for case in cases) == 64585728
    for case in cases:
        fmt, repeat, rows = case["format"], case["repeat"], case["rows"]
        assert (case["arms"][-1] == "normal") == (fmt == "nvfp4")
        assert ("packed16" in case["arms"]) == (fmt == "nvfp4" and rows != 8)
        for mode in case["arms"]:
            cfg, opts = trial.params(fmt, repeat, rows, mode)
            assert cfg["LOADER"] == (3 if mode == "packed16" else 2)
            assert cfg["K"] == (2304 if repeat == 8 else 1152)
            assert ("waves_per_eu" in opts) == (rows == 8)
            assert opts["enable_fp_fusion"] is False
    with pytest.raises(ValueError):
        trial.params("mxfp8", 8, 64, "normal")


def buffers(case):
    r, repeat, nv = case["rows"], case["repeat"], case["format"] == "nvfp4"
    m, k = r // repeat, 2304 if repeat == 8 else 1152
    layouts = [((m, k), "float16" if nv else "bfloat16"), ((128, 2304, k//2 if nv else k), "uint8"),
               ((128, 2304, k//16 if nv else k//32), "uint8"), ((m,), "float32"),
               ((128 if nv else m,), "float32"), ((1 if nv else m,), "float32"),
               ((r*16,), "int32"), ((r,), "int32"), ((1,), "int32"), ((r, 2304), "bfloat16")]
    return [NS(shape=shape, dtype="torch."+dtype, device="cuda:0", is_contiguous=lambda: True,
               data_ptr=lambda: 1600) for shape, dtype in layouts]


def test_dispatch_guards_and_retained_arguments():
    for case in trial.matrix():
        args = buffers(case)
        env = {mode: dict(grouped={(case["rows"], 72): lambda *a, m=mode, **kw: (m, a, kw)})
               for mode in case["arms"]}
        calls = list(device.launchers(env, case, args))
        for mode, run, meta in calls:
            assert run() == (mode, (*args, case["rows"]), dict(**meta["constants"], **meta["options"]))
        for i in range(10):
            for key, value in (("dtype", "torch.bool"), ("data_ptr", lambda: 2), ("data_ptr", lambda: 0),
                               ("device", "cpu"), ("shape", (0,)), ("is_contiguous", lambda: False)):
                changed = buffers(case)
                setattr(changed[i], key, value)
                with pytest.raises(ValueError):
                    device.check_buffers(case, changed)


@pytest.mark.parametrize("rotating", [True, False])
def test_same_bank_sequence_both_orders(rotating):
    log = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 20 if log[-1][0] == "control" else 10

    torch = NS(cuda=NS(Event=Event, synchronize=lambda: None))
    banks = [{name: lambda name=name, i=i: log.append((name, i)) for name in ("control", "normal")}
             for i in range(4)]
    stats = device.measure(torch, banks, "control", "normal", rotating)
    assert stats["paired_ratio"] == 2 and stats["by_order"] == [2, 2] and stats["paired_mad"] == 0
    assert len(log) == 408
    for block in range(20):
        pair = log[8 + block * 20:28 + block * 20]
        assert pair[0][0] == ("control" if block % 2 == 0 else "normal")
        assert pair[10][0] != pair[0][0]
        for i in range(10):
            assert pair[i][1] == pair[10 + i][1] == ((10 * block + i) % 4 if rotating else 0)


@pytest.mark.parametrize("bad", [[0], [0] * 20, [float("nan")] * 20, [float("inf")] * 20, [True] * 20])
def test_reject_bad_timing(bad):
    with pytest.raises(ValueError):
        trial.statistics(bad, [1] * 20)


def case_record(case):
    layers = []
    for layer in case["layers"]:
        steps = []
        for value in ("a", "b", "a"):
            arms = {}
            for i, mode in enumerate(case["arms"]):
                cfg, opts = trial.params(case["format"], case["repeat"], case["rows"], mode)
                arms[mode] = dict(name="_grouped_mm_" + mode, mode=mode, denorm=3,
                                  binary_sha256="f"*64, assembly_sha256="c"*64, text_sha256=str(i)*64,
                                  output=value*64, words=case["rows"]*2304, grid=[case["rows"], 72],
                                  constants=cfg, options=opts)
            steps.append(dict(reference=value*64, arms=arms))
        layers.append(dict(layer=layer, steps=steps))
    timing = {k: trial.statistics([1]*20, [1]*20) for k in trial.pairs(case)}
    return dict(case=case, layers=layers, timing=timing)


def test_evidence_tamper():
    case = list(trial.matrix())[1]
    data = case_record(case)
    trial.check_case(case, data, False)
    with pytest.raises(ValueError):
        trial.check_case(case, data, True)
    for change in ("timing", "ratio", "bank", "stale", "restore", "output", "grid", "denorm", "reuse", "missing"):
        altered = deepcopy(data)
        steps = altered["layers"][0]["steps"]
        arm = steps[0]["arms"]["normal"]
        if change == "timing":
            del altered["timing"]["packed16/rotating"]
        elif change == "ratio":
            altered["timing"]["control/fixed"]["paired_ratio"] = 1.1
        elif change == "bank":
            altered["layers"][0]["layer"] = 20
        elif change == "stale":
            steps[1] = steps[0]
        elif change == "restore":
            steps[2] = steps[1]
        elif change == "output":
            arm["output"] = "d"*64
        elif change == "grid":
            arm["grid"][1] = 71
        elif change == "denorm":
            arm["denorm"] = 0
        elif change == "reuse":
            arm["text_sha256"] = steps[0]["arms"]["control"]["text_sha256"]
        elif change == "missing":
            del steps[0]["arms"]["normal"]
        with pytest.raises(ValueError):
            trial.check_case(case, altered, False)


def test_complete_review_and_rejection_paths():
    # Exercise the report parser only. No device records are written.
    oracle = read(ROOT / "scripts/expert-operands.json")
    assert any(f["sha256"] == oracle["checkpoint_sha256"] for f in models()[MINI]["files"])
    expected = dict(cases=list(trial.matrix()), decoded_sha256=oracle["decoded_sha256"])
    probes, banks = {}, {}
    for fmt, layers in trial.LAYERS.items():
        direct = 30464 if fmt == "nvfp4" else 60198
        counts = {"direct": direct, "scale": 35072 if fmt == "nvfp4" else 4864}
        if fmt == "mxfp8":
            counts["nan"] = 474
        for kind, count in counts.items():
            for mode in (trial.modes(fmt, 64) if kind == "direct" else ["control"]):
                probes[f"{fmt}/{kind}/{mode}"] = dict(name="_decode", denorm=3, mode=mode,
                    binary_sha256="c"*64, assembly_sha256="f"*64, output="e"*64, pairs=count)
        for layer in layers:
            for r in (8, 1):
                key = f"{layer}/{r}"
                banks[key] = dict(arms=trial.modes(fmt, 64), eligible=True, sha256=oracle["decoded_sha256"][key],
                                  words=128*2304*(2304 if r == 8 else 1152))
    data = dict(plan=deepcopy(expected), devices=[dict(arch="gfx90a", name="MI210", supported=True)],
                triton="3.9.0", vllm=runtime()["vllm"], device_execution=True, qualifies=False, capture=False,
                probes=probes, banks=banks, results=[case_record(c) for c in expected["cases"]])
    assert trial.verify(expected, data) == 80
    for key, value in (("device_execution", False), ("qualifies", True), ("capture", True),
                       ("results", data["results"][:-1]), ("devices", [])):
        with pytest.raises(ValueError):
            trial.verify(expected, dict(data, **{key: value}))
    data["capture"] = True
    for result in data["results"]:
        result["timing"] = {}
    assert trial.verify(expected, data, True) == 0
    for target, key, altered in ((banks["23/1"], "sha256", "a"*64), (banks["0/8"], "eligible", False),
                                 (probes["mxfp8/nan/control"], "pairs", 0),
                                 (probes["nvfp4/direct/normal"], "output", "f"*64)):
        before, target[key] = target[key], altered
        with pytest.raises(ValueError):
            trial.verify(expected, data, True)
        target[key] = before
