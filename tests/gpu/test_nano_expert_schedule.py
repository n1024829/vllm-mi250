"""Diagnostic scheduling comparisons on packed Nano banks, including #421."""

import pytest


def same(a, b):
    import torch

    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    if a.dtype == torch.bfloat16:
        a, b = a.view(torch.int16), b.view(torch.int16)
    if not torch.equal(a, b):
        pos = int((a != b).flatten().nonzero()[0].item())
        pytest.fail(f"First different word {pos}: {a.flatten()[pos].item()} vs {b.flatten()[pos].item()}")


class Trace:
    def __init__(self):
        self.words = []

    def stream(self, x, w, s, ids, y, repeat, layout, kernel):
        import torch

        assert "v_mfma" not in kernel.asm["amdgcn"]
        same(layout, torch.argsort(ids.flatten(), stable=True))
        self.words.append(y.clone())

    def start(self, width, ids, x, gains, layout):
        assert width in (384, 504) and layout.numel() == ids.numel()

    def finish(self, ids, x, gains, out, scratch):
        import torch

        acc = torch.zeros_like(out, dtype=torch.float32)
        for i in range(10):
            acc += scratch[3][i::10].float() * gains[:, i : i + 1]
        same(out, acc.bfloat16())


@pytest.mark.parametrize("rows", [504, 384])
def test_packed_block(rows):
    import torch

    from scripts.nano_expert_schedule import scheduled_block
    from vllm_cdna2.models.mistral5 import mistral5_fast as fast
    from vllm_cdna2.models.mistral5.mistral5_launch import expert_block
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    torch.manual_seed(474)
    ids = torch.arange(10, dtype=torch.int32, device="cuda").repeat(rows, 1)
    ids[-1, -1] = 511
    gains = torch.rand(ids.shape, device="cuda")
    gains[::3, 0] = 0
    x = torch.randn(rows, 768, device="cuda", dtype=torch.bfloat16)
    frozen = [t.clone() for t in (ids, gains, x)]
    table = fast.activation_table(routed=True, device="cuda")
    ordered = projector(experts=True, four=True, max_rows=512, prefill_stream=True)

    def bank(k, n):
        w = torch.randint(0, 256, (512, n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.randint(116, 123, (512, n, k // 32), dtype=torch.uint8, device="cuda")
        return w, s

    up, down = bank(768, 4096), bank(4096, 768)

    def run(candidate):
        trace = Trace()
        scratch = tuple(
            x.new_full(shape, torch.nan)
            for shape in (x.shape, (rows * 10, 4096), (rows * 10, 4096), (rows * 10, 768))
        )
        out = torch.full_like(x, torch.nan)
        args = x, ids, gains, up, down, table, scratch, out

        if candidate:
            schedule = scheduled_block(expert_block, expert_block, ordered, width=rows, audit=trace)
            schedule(*args, projector=ordered)
            assert len(trace.words) == 2
        else:
            expert_block(*args, projector=ordered)
        for current, initial in zip((ids, gains, x), frozen, strict=True):
            same(current, initial)
        return (*scratch, out)

    control = run(False)
    for candidate in (True, False):
        for a, b in zip(control, run(candidate), strict=True):
            same(a, b)


@pytest.mark.parametrize("rows", [504, 384])
@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
def test_split_lane(rows, k, n, repeat):
    import torch

    from scripts.nano_expert_schedule import _sorted_stream
    from scripts.nano_tail_stress import operands
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_stream

    ids = torch.arange(10, dtype=torch.int32, device="cuda").repeat(rows, 1)
    ids[-1, -1] = 10
    slots = ids.numel()
    x, w, s = operands(k, n, split=True)
    x = x.cuda().repeat(slots // repeat, 1)
    w, s = w.cuda().repeat(11, 1, 1), s.cuda().repeat(11, 1, 1)
    ref = x.new_full((slots, n), torch.nan)
    opts = dict(num_stages=1, num_warps=1, enable_fp_fusion=False)
    _expert_stream[(slots, n // 16)](x, w, s, ids, ref, k, n, repeat, 16, **opts)
    assert (ref[:, ::8] == 2**-6 + 2**-13).all()
    guarded = x.new_full((slots + 1, n), torch.nan)
    y = guarded[:-1]
    layout = ids.flatten().argsort(stable=True)
    _sorted_stream[(16, n // 16, slots // 16)](x, w, s, ids, y, layout, k, n, repeat, **opts)
    same(y, ref)
    assert guarded[-1].isnan().all()
