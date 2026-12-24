"""Decode selection must leave prefill and multi-row snapshots alone."""

from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5_nano.candidate import Ordered, Tables


def test_wave64_dispatch():
    target = Ordered.__new__(Ordered)
    target.prefill = False
    target.wave64_count = 0
    x = torch.ones(17, 1)
    state = torch.zeros(1)
    conv = torch.zeros(3, 1)

    def step(w, a, rows, history, memory, *, wave64=False):
        calls.append(wave64)
        return rows, history, (memory + 1)[None]

    calls = []
    with (
        patch.object(Tables, "window", side_effect=step),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capture,
    ):
        target.wave64_decode = False
        target.window(None, "", x[:1], conv, state)
        capture.assert_not_called()
        target.wave64_decode = True
        target.window(None, "", x[:1], conv, state)
        target.window(None, "", x, conv, state)
        _, _, states = target.window(None, "", x[:3], conv, state)
        assert states.flatten().tolist() == [1, 2, 3]
        capture.return_value = True
        target.window(None, "", x[:1], conv, state)
    assert calls == [False, True, False, False, False, False, True]
    assert target.wave64_count == 2
