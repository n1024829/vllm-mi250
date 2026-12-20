"""Tests for draft-only scoring and CPU target capture. No checkpoint needed."""

from types import SimpleNamespace

import torch

from tests.helpers.dspark_candidates import paths, phases, single_fork
from vllm_cdna2.models.inkling2_mini.mini_frames import CALL, END, EOS, MODEL, TEXT, THINK


class Head:
    config = SimpleNamespace(markov_rank=1)
    model = SimpleNamespace(markov_head=SimpleNamespace(context=lambda hidden, f: hidden[:, None, :]))

    def compute_base_logits(self, hidden):
        return hidden.new_zeros(len(hidden), 5)

    def markov_step(self, state, prev, context):
        # Depend on the previous choice AND the running state. Forks diverge.
        state = (state + prev[:, None] + 1) % 5
        bias = state.new_zeros(len(state), 5)
        bias.scatter_(1, state.long(), 2)
        bias.scatter_(1, (state.long() + 1) % 5, 1)
        return state, bias

    def markov_logits(self, base, bias):
        return base + bias

    def markov_argmax(self, base, bias):
        return (base + bias).argmax(-1)


def test_fork_reruns_the_recurrence_without_changing_the_primary_path():
    m = Head()
    anchors = torch.tensor([0, 3])
    hidden = torch.zeros(14, 1)
    main, alt, p, runner, logits = paths(m, anchors, hidden, torch.zeros(7, 2, 1))
    assert main[0] == [1, 3, 2, 0, 1, 3, 2]
    assert alt[0] == [2, 4, 4, 4, 4, 4, 4]
    assert main[1][0] == 4 and alt[1][0] == 0
    assert all(0 < v < q[0] < 1 for q, v in zip(p, runner, strict=True))
    for i in (0, 1):
        trace = {
            "first_logits": logits[i],
            "hidden": hidden[:7],
            "state.0": torch.tensor([float(main[i][0])]),
            "f_rnn": torch.zeros(1),
        }
        assert alt[i] == single_fork(m, trace)


def test_controls_and_tool_names_are_separate_from_payload():
    assert phases([MODEL, THINK, 12, END, MODEL, TEXT, 8, END, MODEL, 77, CALL, 42, END, EOS]) == [
        "control",
        "control",
        "reasoning",
        "control",
        "control",
        "control",
        "answer",
        "control",
        "control",
        "control",
        "control",
        "tool",
        "control",
        "control",
    ]
