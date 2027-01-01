"""Device-free gfx90a builds and synthetic slot permutations for #474."""

import os
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest


@pytest.mark.parametrize("k,n,repeat", [(768, 4096, 10), (4096, 768, 1)])
@pytest.mark.parametrize("arm", ["ordered", "sorted", "grouped", "striped"])
def test_compile_schedule(k, n, repeat, arm):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_expert_schedule import _sorted_stream, estimate
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_stream

    args = dict(X="*bf16", W="*u8", S="*u8")
    constants = dict(K=k, N=n, REPEAT=repeat)
    grouped = arm in ("grouped", "striped")
    if grouped:
        fn = estimate
        args.update(Sorted="*i32", Owners="*i32", End="*i32", Out="*bf16", Flag="*u8", R="i32")
        constants.update(BM=32, STRIPED=arm == "striped")
    else:
        args.update(Ids="*i32", Y="*bf16")
        if arm == "ordered":
            fn = _expert_stream
            constants.update(B=16)
        else:
            fn = _sorted_stream
            args.update(Slots="*i64")
    aligned = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(args.values()) if t.startswith("*")}
    compiled = triton.compile(
        ASTSource(fn=fn, signature=args, constexprs=constants, attrs=aligned),
        target=GPUTarget("hip", "gfx90a", 64),
        options=dict(num_warps=2 if grouped else 1, num_stages=1, enable_fp_fusion=False),
    )
    isa = compiled.asm["amdgcn"]
    print(arm, k, compiled.metadata.shared)
    assert compiled.asm["hsaco"] and ".amdhsa_private_segment_fixed_size 0" in isa
    assert ("v_mfma" in isa) == grouped


@pytest.mark.parametrize("width", [384, 504, 512])
def test_isolated_width(width):
    import torch

    from scripts.nano_expert_schedule import scheduled_block

    control, original, ordered = Mock(), Mock(), Mock()
    assert scheduled_block(control, original, ordered) is control
    for bad in (1, 16, 511, True, 512.0):
        with pytest.raises(ValueError):
            scheduled_block(control, original, ordered, width=bad)
    run = scheduled_block(control, original, ordered, width=width)
    for other in (1, 16, 32, 384, 504, 512):
        if other != width:
            assert run(range(other), *([None] * 7)) is control.return_value
    ids = torch.arange(width * 10, dtype=torch.int32).reshape(width, 10) % 512
    args = (range(width), ids, *([None] * 6))
    with pytest.raises(ValueError, match="uncaptured"):
        run(*args, projector=ordered, routing=())
    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(torch.cuda, "is_current_stream_capturing") as cap,
    ):
        cap.return_value = True
        with pytest.raises(ValueError, match="uncaptured"):
            run(*args, projector=ordered)
        original.assert_not_called()
        if width == 512:
            return
        cap.return_value = False
        run(*args, projector=ordered)
        layout = original.call_args.kwargs["routing"]
        assert layout.tolist() == sorted(range(ids.numel()), key=ids.flatten().tolist().__getitem__)
        project = original.call_args.kwargs["projector"]
        with pytest.raises(ValueError, match="TP1"):
            project(ids, ids, ids, ids, ids, "packed", routing=layout)


def test_interpreter():
    result = subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=120,
        stdout=subprocess.PIPE,
        text=True,
    )
    print(result.stdout)
    if "BF16 conversion mismatch" in result.stdout:
        pytest.xfail(
            "Pinned interpreter truncates the #421 split-lane result in both schedules and cast alone"
        )


if __name__ == "__main__":
    import torch

    from scripts.nano_expert_schedule import _sorted_stream, estimate
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_stream

    torch.manual_seed(474)
    opts = dict(num_stages=1, enable_fp_fusion=False)
    for repeat in (1, 10):
        ids = torch.randperm(160).int() % 9
        slots = ids.argsort(stable=True)
        x = torch.randn(160 // repeat, 128).bfloat16()
        w = torch.randint(0, 256, (9, 32, 64), dtype=torch.uint8)
        s = torch.randint(122, 132, (9, 32, 4), dtype=torch.uint8)
        a = torch.full((160, 32), torch.nan, dtype=x.dtype)
        b = torch.full_like(a, torch.nan)
        _expert_stream[(160, 2)](x, w, s, ids, a, 128, 32, repeat, 16, num_warps=1, **opts)
        _sorted_stream[(16, 2, 10)](x, w, s, ids, b, slots, 128, 32, repeat, num_warps=1, **opts)
        assert torch.isfinite(b).all() and torch.equal(a.view(torch.int16), b.view(torch.int16))

    # Nine padded blocks span two strips. Exercise the guard on seven excess programs.
    owners = torch.arange(9, dtype=torch.int32)
    order = torch.full((9, 32), 160, dtype=torch.int32)
    for i in range(9):
        live = torch.where(ids == i)[0]
        order[i, : len(live)] = live.int()
    end = torch.tensor([order.numel()], dtype=torch.int32)
    x = torch.randn(16, 768).bfloat16()
    w = torch.randint(0, 256, (9, 32, 384), dtype=torch.uint8)
    s = torch.full((9, 32, 24), 127, dtype=torch.uint8)
    outputs = []
    for striped, grid in ((False, (9, 1)), (True, (8, 1, 2))):
        y = torch.full_like(a, torch.nan)
        flag = torch.full_like(a, 255, dtype=torch.uint8)
        estimate[grid](
            x, w, s, order, owners, end, y, flag, 160, 768, 32, 10, 32, striped, num_warps=2, **opts
        )
        assert torch.isfinite(y).all() and flag.max() <= 1
        outputs.append((y.view(torch.int16), flag))
    assert all(torch.equal(a, b) for a, b in zip(*outputs, strict=True))

    # Keep both real K loops and the split-lane cancellation witness from #421.
    # A single 16-slot strip crosses a W1 token boundary.
    import triton
    import triton.language as tl

    from scripts.nano_tail_stress import operands

    @triton.jit
    def cast_only(X, Y):
        tl.store(Y, tl.load(X).to(tl.bfloat16))

    for k, repeat in ((768, 10), (4096, 1)):
        x, w, s = operands(k, 16, split=True)
        ids = torch.zeros(16, dtype=torch.int32)
        slots = torch.arange(15, -1, -1)
        x = x.repeat((16 + repeat - 1) // repeat, 1)
        y = torch.full((16, 16), torch.nan, dtype=x.dtype)
        _sorted_stream[(16, 1, 1)](x, w, s, ids, y, slots, k, 16, repeat, num_warps=1, **opts)
        ref = torch.empty_like(y)
        _expert_stream[(16, 1)](x, w, s, ids, ref, k, 16, repeat, 16, num_warps=1, **opts)
        assert torch.isfinite(y).all() and torch.equal(y.view(torch.int16), ref.view(torch.int16))
        # Isolate the interpreter conversion from the scheduling comparison.
        # The device test requires the independently rounded word in all cases.
        total = torch.tensor([2**-6 + 2**-14 - 2**-17 + ((k - 160) // 4) * 2**-24])
        cast = torch.empty(1, dtype=torch.bfloat16)
        cast_only[(1,)](total, cast)
        print(k, total.item(), int(cast.view(torch.int16)[0]), int(y.view(torch.int16)[0, 0]))
        assert total.bfloat16().item() == 2**-6 + 2**-13
        assert (y[:, ::8] == cast).all()
        if not torch.equal(total.bfloat16(), cast):
            assert cast.view(torch.int16).item() == 15488
            print("BF16 conversion mismatch", k)
