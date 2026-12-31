"""Cancellation, packed head capture, input replacement and rollback."""


def test_packed_head_replay():
    import torch

    from vllm_cdna2.models.mistral5_nano import packed_head as ph
    from vllm_cdna2.models.mistral5_nano.ordered_graph import Replay

    triples = [
        (0, 1, 2),
        (0, 2, 1),
        (3, 4, 5),
        (7, 8, 9),
        (15, 16, 17),
        (31, 32, 33),
        (0, 8, 16),
        (0, 16, 32),
        (0, 32, 64),
        (0, 128, 256),
        (0, 1536, 3071),
        (3069, 3070, 3071),
    ]
    head = torch.nn.Module()
    weight = torch.zeros((ph.ROWS, ph.WIDTH), dtype=torch.bfloat16, device="cuda")
    for row, (first, small, last) in enumerate(triples):
        weight[row, first] = 2**24
        weight[row, small] = 1
        weight[row, last] = -(2**24)
    head.register_buffer("weight", weight)
    plan = ph.PackedHead(head)
    x = torch.ones((1, ph.WIDTH), dtype=torch.bfloat16, device="cuda")
    expected = torch.zeros((1, ph.ROWS), dtype=torch.float32, device="cuda")
    expected[0, 1] = 1
    graph = Replay(warmup=True)
    for sign in [1, 1, -1, 1]:
        out = graph.run(lambda row: plan.logits(head, row), x * sign)
        assert torch.equal(out, expected * sign)
    assert graph.calls == 3 and plan.captures == 1 and plan.launches == 2 and plan.fallbacks == 0
    ph.verify(weight, plan.checked(head))
