"""Compare the ordered packed path and its 2,048-key softmax substitution."""

from test_nano_packed_decode_device import identical, observed

from scripts import nano_packed_decode as study


def test_packed_softmax_replay():
    import torch

    from scripts.nano_packed_softmax import selected
    from vllm_cdna2.models.mistral5_nano import prefill_attention

    original = prefill_attention.vector_softmax
    width = study.TOP
    lengths = (*study.LENGTHS[width], 1, 7, 8, 63, 64, 65)
    cases = [study.Case(width, n, reverse) for n in lengths for reverse in (False, True)]
    inputs = study.buffers(width, "cuda")
    study.populate(inputs, cases[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    kernels = []
    with torch.cuda.stream(stream):
        observed(inputs, width, True)
        with selected(kernels.append):
            observed(inputs, width, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        control = observed(inputs, width, True)
        with selected(kernels.append):
            trial = observed(inputs, width, True)
    assert len(kernels) == 2 and kernels[0].asm["amdgcn"] == kernels[1].asm["amdgcn"]
    assert prefill_attention.vector_softmax is original
    for case in [*cases, cases[0]]:
        study.populate(inputs, case)
        buffers = (inputs[0].cache, inputs[2], inputs[3])
        before = [t.clone() for t in buffers]
        reference = observed(inputs, width, False)
        graph.replay()
        identical(reference, control, case)
        identical(reference, trial, case)
        for t, saved in zip(buffers, before, strict=True):
            assert torch.equal(t, saved)
    identical(trial, observed(inputs, width, True), cases[0])
