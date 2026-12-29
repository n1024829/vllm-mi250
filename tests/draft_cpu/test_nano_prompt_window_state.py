"""Check ordered window stitching independently of device arithmetic."""

from types import SimpleNamespace

import torch

from scripts.nano_prompt_windows import _run, widths
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables


def test_window_history_and_slot_commit(monkeypatch):
    bank = SimpleNamespace(ordered=object())
    calls = []

    def step(owner, w, name, rows, past, start, *, verify):
        assert owner is bank.ordered and w is bank and name == "layers.5.attention."
        assert verify and 2 <= len(rows) <= 4
        combined = torch.cat((past, rows))
        snapshots = start + rows.cumsum(dim=0)
        return combined.unfold(0, 4, 1).sum(-1) + snapshots, combined[1:], snapshots

    def observe(w, prefix, rows, past, start, y, history, states):
        assert w is bank and prefix == "layers.5."
        calls.append(len(rows))
        assert torch.equal(history[:2], past[1:])
        assert torch.equal(history[2:], rows)
        assert torch.equal(states[-1], start + rows.sum(dim=0))

    monkeypatch.setattr(Tables, "window", step)
    conv = torch.full((3, 5, 1), -17)
    memory = torch.full((3, 1), -13)
    for n in range(5, 17):
        calls.clear()
        x = torch.arange(1, n + 1).view(-1, 1)
        got = _run(bank, "layers.5.", x, conv, memory, 1, observe)
        expected = [sum(range(max(1, j - 3), j + 1)) + j * (j + 1) // 2 for j in range(1, n + 1)]
        assert got.flatten().tolist() == expected
        assert tuple(calls) == widths(n)
        assert torch.equal(conv[1, :3], x[-3:])
        assert torch.count_nonzero(conv[1, 3:]) == 0
        assert memory[1].item() == n * (n + 1) // 2
        assert (conv[[0, 2]] == -17).all() and (memory[[0, 2]] == -13).all()
