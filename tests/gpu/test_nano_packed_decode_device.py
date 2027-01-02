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
    import torch

    cases = [study.Case(width, n, bool(i % 2)) for i, n in enumerate(study.LENGTHS[width])]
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


def test_packed_target_write_select_and_replay():
    """Compare the installed ordered call including the new token's cache write."""
    import torch

    from vllm_cdna2.models.mistral5_nano import candidate, sparse

    pages, m, q, _, lut = study.buffers(study.TOP, "cuda")
    op = object.__new__(candidate.Ordered)
    op.prefill_kernel = "wide16_expert128_qkv"
    op.prefill, op.prefill_count, op.lut = True, 0, lut
    rng = torch.Generator().manual_seed(520)

    def data(*shape):
        return torch.randn(shape, generator=rng).bfloat16().cuda()

    kv, iq, key, weights = data(1, 512), data(1, 4, 128), data(1, 128), data(1, 4)

    def prepare(case):
        # Initialise every causal index row. Leave the final slot and all
        # unrelated pages poisoned until Ordered.attend writes the new token.
        n = case.length - 1
        pages.cache.fill_(255)
        m.table.copy_(torch.tensor([case.table], dtype=torch.int32))
        m.ends.fill_(case.length)
        m.slots.fill_(case.slot(n))
        pos = torch.arange(n, device="cuda")
        slots = m.table[0, pos // pages.p].long() * pages.p + pos % pages.p
        prior = sparse.Batch(m.table, slots, torch.zeros_like(pos, dtype=torch.int32), (pos + 1).int(), 4096)
        pages.write(prior, data(n, 128), data(n, 512))
        for t in (q, kv, iq, key, weights):
            t.copy_(data(*t.shape))

    def step():
        return op.attend(pages, m, q, kv, iq, key, weights)

    def body(_):
        return tuple(step() for _ in range(8))

    packed = op.bind_packed_decode(body)
    cases = [
        study.Case(study.TOP, n, bool(i % 2)) for i, n in enumerate((2049, 2816, 2817, 3969, 4096, 2049))
    ]
    prepare(cases[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        packed(None)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    selected = []
    select = pages.select

    def observe(*args):
        ids = select(*args)
        selected.append(ids.clone())
        return ids

    with patch.object(pages, "select", observe), torch.cuda.graph(graph, stream=stream):
        outputs = packed(None)
    assert len(selected) == len(outputs) == 8
    for case in cases:
        prepare(case)
        before = pages.cache.clone()
        expected = step()
        expected_ids = pages.select(m, iq, weights)
        written = pages.cache.clone()
        assert torch.isfinite(expected).all() and not torch.equal(before, written)
        pages.cache.copy_(before)
        graph.replay()
        assert torch.equal(pages.cache, written)
        for ids, out in zip(selected, outputs, strict=True):
            assert torch.equal(ids, expected_ids)
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert op.prefill_count == 0 and op._packed_sites is None
