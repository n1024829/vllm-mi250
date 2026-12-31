"""Private-data-free format checks and independent perturbations."""

import copy
import math

import pytest
import torch

from scripts import nano_format as fmt
from scripts import nano_format_quality as study
from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import quality as q


def test_scalar_codes():
    assert fmt.encode(-0.0) == 128 and fmt.encode(0.0) == 0
    assert fmt.encode(1e30) == 126 and fmt.encode(-449) == 254
    assert fmt.GRID[1] == 2**-9 and fmt.GRID[126] == 448
    for i, (a, b) in enumerate(zip(fmt.GRID, fmt.GRID[1:])):
        mid = (a + b) / 2
        assert fmt.encode(mid) == i + i % 2
        assert fmt.encode(-mid) == 128 + i + i % 2
        assert fmt.encode(math.nextafter(mid, a)) == i
        assert fmt.encode(math.nextafter(mid, b)) == i + 1
    for bad in ([0] * 31, [float("nan")] * 32, [float("inf")] * 32):
        with pytest.raises(ValueError):
            fmt.group(bad)
    assert fmt.group([448] * 32)[0] == 1
    assert fmt.group([450] * 32)[0] == 2
    assert fmt.group([0] * 32)[0] == 2**-127
    assert fmt.group([0] * 32, local=True)[0] == 0
    assert fmt.group([2**-133] * 32)[1] == [8] * 32
    assert fmt.group([2**-133] * 32, local=True)[1] == [4] * 32


def test_screen(capsys):
    fmt.screen("cpu")
    output = capsys.readouterr().out
    assert "'scale': 26, 'codes': 800, 'values': 0" in output
    assert output.count("nonfinite reconstruction 32") == 2
    assert output.count("nonfinite reconstruction 0") == 2


def test_statistics():
    assert study.paired_bound([(True, True)] * 88)["verdict"] == "inconclusive"
    assert study.paired_bound([(False, False)] * 440)["verdict"] == "inconclusive"
    assert study.paired_bound([(True, True)] * 439 + [(True, False)])["verdict"] == "fail"
    assert study.paired_bound([(True, True)] * 440)["lower"] > -0.01


def capture(case):
    route = dict(
        logits=torch.zeros(1, 512),
        bias=torch.zeros(512),
        ids=torch.arange(10)[None, :],
        gains=torch.full((1, 10), 0.1) * 3.16,
        executed=torch.arange(10)[None, :],
        mixed=torch.zeros(1, 768, dtype=torch.bfloat16),
        down=torch.zeros(1, 10, 768, dtype=torch.bfloat16),
    )
    return dict(
        logits=torch.arange(16, dtype=torch.float32).repeat(32, 1),
        fixture=digest(case),
        tokens=[15, 2],
        scores=[-0.5, -0.5],
        finish="stop",
        correct=True,
        margins=[1.0, 1.0],
        mask=torch.tensor([True, False]),
        state={k: torch.zeros(1) for k in ("prefill", "decode")},
        routes={"layer": route},
    )


def pair(monkeypatch, change=lambda t: None, exposure=1, stale=False):
    monkeypatch.setattr(q, "VOCAB", 16)
    case = dict(id=["heldout", "code", 0], answer="7", teacher=[15] * 32, protocol=q.ANSWER_PROTOCOL)
    a = capture(case)
    b = copy.deepcopy(a)
    rollback = copy.deepcopy(a)
    if stale:
        rollback["state"]["decode"].fill_(1)
    change(b)
    return study.compare(
        case,
        a,
        b,
        checkpoints=set(a["state"]),
        expected_mask=a["mask"],
        exposure=exposure,
        grades=(True, True),
        rollback=rollback,
    )


def test_control(monkeypatch):
    assert pair(monkeypatch)["within"]
    with pytest.raises(ValueError, match="Fallback"):
        pair(monkeypatch, exposure=0)
    with pytest.raises(ValueError, match="Recurrent"):
        pair(monkeypatch, stale=True)


@pytest.mark.parametrize(
    "fault",
    [
        lambda t: t["routes"]["layer"]["executed"].zero_(),
        lambda t: t["routes"]["layer"]["ids"].zero_(),
        lambda t: t["routes"]["layer"]["gains"].zero_(),
        lambda t: t["routes"]["layer"]["down"].fill_(1),
        lambda t: t["state"]["prefill"].fill_(float("nan")),
        lambda t: t["mask"].logical_not_(),
        lambda t: t.update(finish="length"),
        lambda t: t.update(tokens=[14, 2]),
        lambda t: t.update(correct=False),
        lambda t: t["logits"].fill_(float("inf")),
    ],
)
def test_reject(monkeypatch, fault):
    with pytest.raises(ValueError):
        pair(monkeypatch, fault)
