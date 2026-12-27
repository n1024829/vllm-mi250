"""Numerical controls for the single-row GDP reduction diagnostic."""

import pytest
import torch

from scripts import nano_decode_gemv as study


@pytest.mark.parametrize("parallel", [False, True])
def test_decode_gemv_exact_integer_products_and_invalid_inputs(parallel):
    g = torch.Generator().manual_seed(111)
    x = torch.randint(-4, 5, (1, 3072), generator=g).bfloat16()
    w = torch.randint(-4, 5, (9, 3072), generator=g).bfloat16()
    y = study.reduce_cpu(x, w, parallel=parallel)
    assert y.dtype == torch.float32 and torch.equal(y, x.float() @ w.float().T)
    for a, b in ((x.repeat(2, 1), w), (x, w[:, :-1]), (x, w.float()), (x, w[:0]), (x.float(), w)):
        with pytest.raises(ValueError, match="one CPU BF16"):
            study.reduce_cpu(a, b, parallel=parallel)
    w[0, 0] = torch.inf
    with pytest.raises(ValueError, match="Non-finite"):
        study.reduce_cpu(x, w, parallel=parallel)


def test_decode_gemv_cancellation_distinguishes_the_trees():
    x = torch.ones(1, 3072, dtype=torch.bfloat16)
    w = torch.zeros(3, 3072, dtype=torch.bfloat16)
    # The eight-lane control loses the unit at column 8 before cancellation.
    w[0, [0, 8, 2]] = torch.tensor([2**25, 1, -(2**25)], dtype=x.dtype)
    # Different lane assignment reverses which tree loses the unit.
    w[1, [0, 1, 4]] = torch.tensor([2**25, 1, -(2**25)], dtype=x.dtype)
    w[2, 0], w[2, -1] = 1, 2**-8
    ordered = study.reduce_cpu(x, w, parallel=False)
    parallel = study.reduce_cpu(x, w, parallel=True)
    assert ordered.tolist() == [[0, 1, 1 + 2**-8]]
    assert parallel.tolist() == [[1, 0, 1 + 2**-8]]
    assert ordered.bfloat16()[0, 2] == parallel.bfloat16()[0, 2] == 1


def test_rounding_checks_only_disputed_rows():
    x = torch.ones(3072, dtype=torch.bfloat16)
    w = torch.zeros(4, 3072, dtype=x.dtype)
    w[:, 0] = 1
    control = torch.tensor([1, 0, 0, 1], dtype=x.dtype)
    candidate = torch.tensor([0, 1, 2, 1], dtype=x.dtype)
    assert study.rounding(x, w, control, candidate) == {"ordered": 1, "parallel": 1, "neither": 1}
    assert study.rounding(x, w, control, control) == {"ordered": 0, "parallel": 0, "neither": 0}


def test_isolation_replays_one_changed_projection_at_a_time(monkeypatch):
    x = torch.ones(1, dtype=torch.bfloat16)
    fields = ("wq", "wk", "wv", "memory", "readout", "residual")
    row = dict(x=x, **{k: x * 0 for k in fields})
    control = [row] * (study.STEPS + 1)
    candidate = [row] + [dict(row, wq=x, wk=x * 2, wv=x * 4)] * study.STEPS

    def capture(*args, decode_project):
        rows = [row]
        for _ in range(study.STEPS):
            y = sum(decode_project(x[None], None, key) for key in study.KEYS)[0]
            rows.append(dict(row, memory=y))
        return rows, []

    monkeypatch.setattr(study.layer0_probe, "capture", capture)
    for k, expected in zip(study.KEYS, [1, 2, 4], strict=True):
        diff = study.isolate({}, None, 1, control, candidate, k)
        assert [r["memory"]["max_abs"] for r in diff] == [expected] * study.STEPS


def test_query_timing_requires_both_histories_and_unchanged_downstream_state():
    def case():
        return dict(
            combined=[{"wq": dict(unequal=1, rounding={"parallel": 1})} for _ in range(study.STEPS)],
            isolated={
                "wq": [
                    {k: dict(unequal=0) for k in ("memory", "readout", "residual")}
                    for _ in range(study.STEPS)
                ]
            },
        )

    cases = {"english": case(), "code": case()}
    study.check_query_screen(cases)
    with pytest.raises(ValueError, match="Missing"):
        study.check_query_screen({"english": case()})
    for key in ("memory", "readout", "residual"):
        cases["code"] = case()
        cases["code"]["isolated"]["wq"][-1][key]["unequal"] = 1
        with pytest.raises(ValueError, match=key):
            study.check_query_screen(cases)
    cases["code"] = case()
    cases["english"]["combined"][-1]["wq"]["rounding"]["parallel"] = 0
    with pytest.raises(ValueError, match="rounding"):
        study.check_query_screen(cases)
