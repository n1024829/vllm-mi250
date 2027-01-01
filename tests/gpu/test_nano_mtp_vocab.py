"""Full-size synthetic vocabulary checks for the depth-one projection experiment."""

from types import SimpleNamespace as NS


def test_mtp_vocab_capture():
    import pytest
    import torch

    from vllm_cdna2.models.mistral5_nano import vocab_head
    from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph
    from vllm_cdna2.models.mistral5_nano.integration import Nano, Vocabulary
    from vllm_cdna2.models.mistral5_nano.ordered_graph import address

    generator = torch.Generator(device="cuda").manual_seed(467)

    def draw(rows):
        return torch.randn((rows, 3072), device="cuda", dtype=torch.bfloat16, generator=generator)

    weight = draw(262144)
    head = Vocabulary(weight)
    mode = vocab_head.MTP_CACHED_FP32
    cache = vocab_head.prepare(head, mode)
    assert vocab_head.receipt(head)["cache_bytes"] == vocab_head.PUBLISHER_CACHE_BYTES
    embed = NS(_vocab_head_source=head._vocab_head_source)
    bank = NS(embed_tokens=embed, observer=None, ordered=object())

    def worker():
        worker = NS(model=bank, lm_head=head, vocab_head_mode=mode)
        worker._logits = lambda x: Nano._logits(worker, x)
        return worker

    target, draft = worker(), worker()
    assert vocab_head.mtp_cache(draft) is cache
    graph = DecodeGraph(verify=1)
    for _ in range(2):
        graph.owner = torch.cuda.current_stream()
        graph.identity = (bank, bank.ordered, address(weight))
        graph.head = graph.new_replay()
        for step in range(4):
            x = draw(2)
            expected = vocab_head.logits(x, head, vocab_head.OFF)
            graph.pending_head = True
            actual = graph.logits(target, x)
            assert graph.head.calls == step and graph.mtp_weight is cache
            assert torch.isfinite(actual).all()
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            proposal = draft._logits(x[:1])
            control = vocab_head.logits(x[:1], head, vocab_head.OFF)
            assert torch.equal(proposal.view(torch.int32), control.view(torch.int32))
        graph.invalidate()
        assert graph.mtp_weight is None
    assert vocab_head.release(head)
    with pytest.raises(RuntimeError, match="binding"):
        draft._logits(x[:1])
    assert torch.equal(vocab_head.logits(x, head, vocab_head.OFF), expected)
