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

    def estimate(self, x, w, s, ids, y, repeat, routing, mask, kernel):
        assert "v_mfma" in kernel.asm["amdgcn"] and mask.max() <= 1
        self.words.extend((y.clone(), mask.clone()))

    def packed(self, repeat, mask, kernel):
        self.words.append(mask.clone())

    def repaired(self, x, w, s, ids, y, repeat, mask, kernel):
        assert "v_mfma" not in kernel.asm["amdgcn"]
        self.words.append(y.clone())

    def stream(self, x, w, s, ids, y, repeat, layout, kernel):
        import torch

        assert "v_mfma" not in kernel.asm["amdgcn"]
        same(layout, torch.argsort(ids.flatten(), stable=True))
        self.words.append(y.clone())

    def start(self, width, ids, x, gains, layout):
        if width == 512:
            from scripts.nano_grouped_screen import check_tiles

            assert check_tiles(ids, layout, 32)["padding"] > 0

    def finish(self, ids, x, gains, out, scratch):
        import torch

        acc = torch.zeros_like(out, dtype=torch.float32)
        for i in range(10):
            acc += scratch[3][i::10].float() * gains[:, i : i + 1]
        same(out, acc.bfloat16())


@pytest.mark.parametrize("rows", [512, 504, 384])
def test_packed_block(rows):
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from scripts.nano_expert_schedule import grouped, scheduled_block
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

        def base(a, w, s, route, y, mode, *, repeat=1, routing=None):
            grouped(a, w, s, route, y, repeat, routing, striped=False, audit=trace)

        if candidate:
            schedule = scheduled_block(expert_block, expert_block, ordered, width=rows, audit=trace)
            schedule(*args, projector=ordered)
            assert len(trace.words) == (8 if rows == 512 else 2)
        elif rows == 512:
            routing = moe_align_block_size(ids, 32, 512, pad_sorted_ids=True)
            expert_block(*args, routing=routing, projector=base)
        else:
            expert_block(*args, projector=ordered)
        for current, initial in zip((ids, gains, x), frozen, strict=True):
            same(current, initial)
        return (*scratch, out, *(trace.words if rows == 512 else ()))

    control = run(False)
    for candidate in (True, False):
        for a, b in zip(control, run(candidate), strict=True):
            same(a, b)


@pytest.mark.parametrize("rows", [504, 384, 512])
@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
def test_split_lane(rows, k, n, repeat):
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from scripts.nano_expert_schedule import _sorted_stream, grouped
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
    if rows == 512:
        routing = moe_align_block_size(ids, 32, 512, pad_sorted_ids=True)
        a, b = Trace(), Trace()
        grouped(x, w, s, ids, y, repeat, routing, striped=False, audit=a)
        y.fill_(torch.nan)
        grouped(x, w, s, ids, y, repeat, routing, striped=True, audit=b)
        for before, after in zip(a.words, b.words, strict=True):
            same(before, after)
        # A shared filter failure blocks ordered equivalence even with identical schedules.
        same(y, ref)
    else:
        layout = ids.flatten().argsort(stable=True)
        _sorted_stream[(16, n // 16, slots // 16)](x, w, s, ids, y, layout, k, n, repeat, **opts)
        same(y, ref)
    assert guarded[-1].isnan().all()
