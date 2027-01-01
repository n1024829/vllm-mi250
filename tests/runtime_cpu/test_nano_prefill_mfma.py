"""Compile for gfx90a and check the arithmetic screen on tiny CPU operands."""

import pytest


def test_matrix_instructions():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_prefill_mfma import OPTIONS, OUTPUT, WIDTH, _project

    source = ASTSource(
        fn=_project,
        signature=dict(X="*bf16", W="*bf16", Y="*fp32", T="i32"),
        constexprs=dict(N=OUTPUT, K=WIDTH),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    compiled = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
    assert any("v_mfma_f32" in line and "bf16" in line for line in compiled.asm["amdgcn"].splitlines())


def test_error_and_rounding_controls():
    import torch

    from scripts.nano_prefill_mfma import compare, multiply

    x = torch.tensor([[1.0, -1.0, 2.0]], dtype=torch.bfloat16)
    y = torch.tensor([[6.0]])
    assert compare(x, x, y, y, exact=True)["changed_bf16"] == 0
    with pytest.raises(ValueError, match="Unexplained"):
        compare(x, x, y, y + 1, exact=False)
    with pytest.raises(ValueError, match="Unexplained"):
        compare(x, x, y, y * torch.nan, exact=False)
    with pytest.raises(ValueError, match="operands"):
        multiply(x, x, "triton")
    a = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    b = torch.tensor([[1.0, 2**-8]], dtype=torch.bfloat16)
    ref = torch.tensor([[1.0 + 2**-8]])
    trial = torch.nextafter(ref, torch.tensor([[2.0]]))
    d = compare(a, b, ref, trial, exact=False)
    assert d["first"] == [0, 0] and d["ordered_matches"] == d["changed_bf16"] == 1
    with pytest.raises(ValueError, match="Integer projection"):
        compare(a, b, ref, trial, exact=True)


def test_selective_recomputation_instruction_paths():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_prefill_mfma import OPTIONS, OUTPUT, WIDTH, _repair, _screen

    def isa(kernel, signature, options):
        source = ASTSource(
            fn=kernel,
            signature=signature,
            constexprs=dict(N=OUTPUT, K=WIDTH),
            attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
        )
        return triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=options).asm["amdgcn"]

    screen = isa(_screen, dict(X="*bf16", W="*bf16", Y="*fp32", Flag="*u8", T="i32"), OPTIONS)
    assert any("v_mfma_f32" in line and "bf16" in line for line in screen.splitlines())
    repair = isa(
        _repair,
        dict(X="*u16", W="*u16", Y="*fp32", Positions="*i64", Size="i32", Total="i32"),
        dict(num_warps=1, num_stages=1, enable_fp_fusion=False),
    )
    assert "v_mul_f32" in repair and "v_add_f32" in repair
    assert "v_fma_f32" not in repair and "v_mfma" not in repair
