"""One ordered Nano layer with two possible committed prefixes and a spare slot."""

import torch

from vllm_cdna2.models.mistral5_nano import candidate, ordered_graph
from vllm_cdna2.models.mistral5_nano.decode_graph import VerificationReads
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables


def check_window(device):
    class Bank(dict):
        batch_mtp_gdp = True
        mtp_batched_windows = 0

    rng = torch.Generator(device=device).manual_seed(466)

    def draw(*shape):
        return (torch.randn(*shape, generator=rng, device=device) * 0.02).bfloat16()

    reads = VerificationReads()
    reads.windows = reads.windows[:1]
    prefix = reads.windows[0]
    layer = prefix.removesuffix("attention.")
    bank = Bank()
    for part, size in zip("qkv", (3072, 9216, 4608), strict=True):
        bank[prefix + part + "_conv1d.weight"] = draw(size, 4)
    for name in ("decay.A_log", "decay.dt_bias"):
        bank[prefix + name] = draw(24)
    bank[prefix + "o_norm.weight"] = draw(1536)
    for name, rows in dict(wq=3072, wk=9216, wv=4608, w_beta=72, w_decay=24, wo_gate=1536, wo=3072).items():
        width = 1536 if name == "wo" else 3072
        bank[prefix + name + ".weight"] = draw(rows, width if device == "cuda" else 1)
    ordered = bank.ordered = object.__new__(candidate.Ordered)
    Tables.__init__(ordered, bank, convolution="vector", reference_tail=True)
    ordered.divide_readout = True
    x = draw(2, 3072)
    indices = torch.tensor([1, 2, 0], device=device)
    control = (draw(4, 4, 16896), draw(4, 24, 64, 128).float())
    trial = tuple(t.clone() for t in control)

    def step(rows):
        return ordered_graph.recurrent_one(bank, layer, rows, trial, indices)

    def shared():
        return reads.run(bank, step, x)

    if device == "cuda":
        # Warm on a side stream, then restore both slots before the first replay.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            shared()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            result = shared()
        assert reads.warmups == reads.captures == 1
        for dst, src in zip(trial, control, strict=True):
            dst.copy_(src)

    for i, slots in enumerate(([1, 2, 0], [1, 2, 1], [1, 2, 0], [2, 3, 0])):
        indices.copy_(torch.tensor(slots, device=device))
        x[i % 2].neg_()
        expected = ordered_graph.recurrent_one(bank, layer, x, control, indices)
        if device == "cuda":
            graph.replay()
        else:
            result = shared()
        assert ordered.verification_reads is None
        for a, b in zip((expected, *control), (result, *trial), strict=True):
            assert torch.isfinite(a).all() and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        assert not torch.equal(trial[1][slots[0]], trial[1][slots[1]])
