"""Check ordered attention before timing, including replay with changed cache pages."""

from unittest.mock import patch

import pytest

from scripts import nano_packed_decode as study


def observed(inputs, width, packed):
    from vllm_cdna2.models.mistral5_nano import ordered_sigmoid, prefill_attention

    module = prefill_attention if packed else ordered_sigmoid
    softmax = module.vector_softmax
    seen = []

    def record(scores, live):
        prob = softmax(scores, live)
        seen.append((scores.clone(), live.clone(), prob.clone()))
        return prob

    with patch.object(module, "vector_softmax", record):
        out = study.launch(inputs, width, packed)
    (trace,) = seen
    return *trace, out


def identical(ref, trial, case):
    import torch

    scores, live, prob, out = ref
    actual, mask, weights, result = trial
    n = min(case.length, study.TOP)
    assert torch.equal(live, mask)
    assert live.shape == (1, case.width) and live[:, :n].all() and not live[:, n:].any()
    assert scores.shape == prob.shape == (1, 16, case.width)
    assert out.shape == (1, 16, 256)
    for x, y, dtype, bits in (
        (scores[:, :, :n], actual[:, :, :n], torch.float32, torch.int32),
        (prob, weights, torch.float32, torch.int32),
        (out, result, torch.bfloat16, torch.int16),
    ):
        assert x.dtype == y.dtype == dtype and torch.isfinite(x).all()
        assert torch.equal(x.view(bits), y.view(bits))
    assert not torch.count_nonzero(prob[:, :, n:])


@pytest.mark.parametrize("width", study.LENGTHS)
def test_one_query_packed_graph(width):
    cases = [study.Case(width, n, bool(i % 2)) for i, n in enumerate(study.LENGTHS[width])]
    check_replay(width, cases)


@pytest.mark.parametrize("unroll", [8, 16, 32])
def test_full_mix_replay(unroll):
    from scripts.nano_packed_mix import attention, original, selected

    lengths = (*study.LENGTHS[study.TOP], 1, 7, 8, 63, 64, 65)
    cases = [study.Case(study.TOP, n, reverse) for n in lengths for reverse in (False, True)]
    with selected(unroll):
        check_replay(study.TOP, cases)
    assert attention._product is original


def check_replay(width, cases):
    import torch

    inputs = study.buffers(width, "cuda")
    study.populate(inputs, cases[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for packed in (False, True):
            observed(inputs, width, packed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        reference = observed(inputs, width, False)
        trial = observed(inputs, width, True)
    # End with the original pages and lengths to check re-entry after shorter rows.
    for case in [*cases, cases[0]]:
        study.populate(inputs, case)
        before = [x.clone() for x in (inputs[0].cache, inputs[2], inputs[3])]
        expected = observed(inputs, width, False)
        graph.replay()
        identical(expected, reference, case)
        identical(expected, trial, case)
        for x, y in zip(before, (inputs[0].cache, inputs[2], inputs[3]), strict=True):
            assert torch.equal(x, y)
    identical(reference, observed(inputs, width, False), cases[0])
