"""Exercise the installed one-row graph kernels on MI210."""

from unittest.mock import patch


def test_probabilities():
    rows, width = 1, 128
    import torch

    from vllm_cdna2.models.mistral5_nano import short_softmax as trial
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    gen = torch.Generator(device="cuda").manual_seed(219 + rows)
    score = torch.randn(rows, 16, width, device="cuda", generator=gen) * 2
    score[:, 1] = 12.0
    score[:, 2, :8] = torch.tensor([0.0, -86, -88, -100, -103, -104, -105, -1.0e30], device="cuda")
    score[:, 2, 8:] = -1.0e30
    score[:, 3, :2] = torch.tensor([3.0e38, -3.0e38], device="cuda")
    values = torch.randn(rows, width, 512, device="cuda", generator=gen)
    kernel = trial._softmax
    launches = []

    class Check:
        def __getitem__(self, grid):
            assert grid == (rows * 16,)

            def launch(*args, **opts):
                assert args[3] == width and opts == dict(trial.OPTS, allow_flush_denorm=False)
                compiled = kernel[grid](*args, **opts)
                assert compiled.n_spills == 0
                launches.append(width)
                return compiled

            return launch

    cases = [[i] for i in (*range(1, 17), 69, 70, 127, 128)]
    for lengths in cases:
        counts = torch.tensor(list(lengths), dtype=torch.int32, device="cuda")
        live = torch.arange(width, device="cuda")[None, :] < counts[:, None]
        masked = score.masked_fill(~live[:, None, :], torch.nan)
        original = masked.view(torch.int32).clone()
        mask = live.clone()
        expected = vector_softmax(masked, live)
        assert torch.isfinite(expected).all()

        def mix(prob):
            out = torch.empty(rows, 16, 256, device="cuda", dtype=torch.bfloat16)
            _mix[(rows, 16)](prob, values, out, counts, width, **trial.OPTS)
            return out.view(torch.int16)

        with patch.object(trial, "_softmax", Check()):
            for _ in range(2):
                result = trial.probabilities(masked, live)
                assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
                assert torch.equal(mix(result), mix(expected))
        assert torch.equal(masked.view(torch.int32), original) and torch.equal(mask, live)
    assert launches == [width] * (2 * len(cases))


def test_grouped_graph_views():
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv
    from vllm_cdna2.models.mistral5_nano.short_gdp import OPTIONS, ROWS, WIDTH
    from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph

    gen = torch.Generator(device="cuda").manual_seed(266)
    short = ShortGraph()
    prefix = short.windows[0]
    x = torch.randn(1, WIDTH, device="cuda", generator=gen).bfloat16()
    bank = {}
    expected = []
    for name, n in zip(("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"), ROWS, strict=True):
        w = torch.randn(n, WIDTH, device="cuda", generator=gen).bfloat16()
        bank[prefix + name + ".weight"] = w
        y = torch.empty((1, n), device="cuda", dtype=torch.float32)
        ordered_mv[(n // 8, 1)](x.view(torch.uint16), w.view(torch.uint16), y, n, WIDTH, **OPTIONS)
        expected.append(y.bfloat16())
    short.active = True
    joined, beta, decay, gate = short.project(bank, prefix, x)
    assert short.calls == 1
    assert len({v.untyped_storage().data_ptr() for v in (joined, beta, decay, gate)}) == 1
    parts = (*joined.split(ROWS[:3], -1), beta, decay, gate)
    for actual, ref in zip(parts, expected, strict=True):
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
