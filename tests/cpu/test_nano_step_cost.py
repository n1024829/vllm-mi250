from types import SimpleNamespace as NS

import pytest

from vllm_cdna2.models.mistral5_nano.step_cost import materialized_bytes, opportunities


def test_censored_suffix_does_not_count_as_rejection():
    stats = opportunities([(6, 1), (3, 1), (3, 2), (3, 3), (3, 1)], 2)
    assert stats == dict(accepted=[2, 1], reached=[3, 2], steps=3, committed=6)
    with pytest.raises(ValueError):
        opportunities([(6, 1), (2, 3), (2, 1)], 1)


def test_padded_token_and_selected_scores_only():
    t = NS(numel=lambda: 3, element_size=lambda: 4)
    output = NS(
        sampled_token_ids=NS(nbytes=8),
        num_sampled_tokens_np=NS(nbytes=4),
        logprobs_tensors=NS(logprobs=t, logprob_token_ids=t, cu_num_generated_tokens=[0, 1]),
    )
    assert materialized_bytes(output) == dict(
        sampled_token_ids=8, num_sampled_tokens_np=4, logprobs=12, logprob_token_ids=12
    )


@pytest.mark.parametrize("depth", [1, 2])
def test_direct_state_traffic_omits_temporary_stack_and_convolution(depth):
    from vllm_cdna2.models.mistral5_nano.step_cost import snapshot_bytes

    saved = snapshot_bytes(depth, direct=False) - snapshot_bytes(depth, direct=True)
    assert saved == 32 * 2 * ((depth + 1) * 24 * 64 * 128 * 4 + (depth + 3) * 16896 * 2)


def test_terminal_window_and_pipelined_lookahead_are_not_calibration_data():
    from vllm_cdna2.models.mistral5_nano.step_cost import committed_progress

    trace = dict(widths=[6, 3, 3, 3, 3], outputs=[1, 2, 1, 3, 2])
    assert committed_progress(trace, 2, 5) == dict(accepted=[1, 0], reached=[2, 1], steps=2, committed=3)
    with pytest.raises(ValueError, match="Missing terminal"):
        committed_progress(trace, 2, 10)
    with pytest.raises(ValueError, match="extra"):
        committed_progress(trace, 2, 4)


def test_lookahead_is_not_scored_even_when_runner_reports_an_empty_tail():
    from vllm_cdna2.models.mistral5_nano.step_cost import committed_progress

    trace = dict(widths=[7, 2, 2, 2], outputs=[1, 2, 2, 0])
    assert committed_progress(trace, 1, 4) == dict(accepted=[1], reached=[1], steps=1, committed=2)
    with pytest.raises(ValueError):
        committed_progress(trace, 1, 6)


def test_position_progress_excludes_terminal_and_supports_eager_tail():
    from vllm_cdna2.models.mistral5_nano.step_cost import position_progress

    steps = [[3968, 3969], [3969, 3970], [3971]]
    expected = dict(accepted=[1], reached=[2], steps=2, committed=3)
    assert position_progress(steps, 3968, 5, 1) == expected
    assert position_progress(steps + [[3972]], 3968, 5, 1) == expected
    for bad in (steps[1:], steps[:-1], steps + [[3972], [3973]], [[3968, 3970], *steps[1:]]):
        with pytest.raises(ValueError):
            position_progress(bad, 3968, 5, 1)
