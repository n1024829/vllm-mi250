import json
import os
from types import SimpleNamespace

import pytest
import torch

from scripts import mi210_m210 as screen


@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
def test_word_rejection_requires_control_recovery(monkeypatch, capsys, mixture, rollback):
    monkeypatch.setenv(screen.FLAG, "0")
    data = screen.fixture(torch, 16, "cpu")
    ordered = SimpleNamespace(softmax_dispatches=0)
    orders = []

    def softmax(scores, live):
        flag = int(os.environ[screen.FLAG])
        orders.append(flag)
        ordered.softmax_dispatches += flag
        result = torch.zeros_like(scores)
        if (flag and not mixture) or (len(orders) == 3 and not rollback):
            result.view(torch.int32)[1, 2, 3] = 1
        return result

    class Mix:
        def __getitem__(self, key):
            def run(prob, rows, y, *args):
                y.zero_()
                if mixture and orders[-1]:
                    y.view(torch.int16)[1, 2, 3] = -32768

            return run

    ordered.vector_softmax = softmax
    if not rollback:
        with pytest.raises(RuntimeError, match="Control failed to recover"):
            screen.parity(torch, ordered, Mix(), {}, data)
        assert orders == [0, 1, 0]
        return
    with pytest.raises(screen.WordMismatch):
        screen.parity(torch, ordered, Mix(), {}, data)
    assert orders == [0, 1, 0]
    record = json.loads(capsys.readouterr().out)["difference"]
    assert record == dict(
        width=16,
        seed=226,
        index=[1, 2, 3],
        flag="1",
        expected=0,
        count=1,
        live=7,
        observed=32768 if mixture else 1,
        bits=16 if mixture else 32,
        tensor="mixture" if mixture else "probability",
    )
