"""Compile one representative per load width without initializing a device."""

import pytest


@pytest.mark.parametrize("plan", [(8, 1, 1, 2, 1), (8, 2, 2, 1, 2), (16, 4, 4, 1, 2)])
def test_ordered_loads_gfx90a(plan):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_prefill_loads import PLANS, _wide_load

    assert plan in PLANS
    rows, waves, width, unroll, stages = plan
    source = ASTSource(
        fn=_wide_load,
        signature=dict(X="*u16", W="*u16", Y="*fp32", M="i32", T="i32"),
        constexprs=dict(K=3072, R=rows, V=width, U=unroll),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", "gfx90a", 64),
        options=dict(num_warps=waves, num_stages=stages, enable_fp_fusion=False),
    )
    isa = compiled.asm["amdgcn"]
    assert "v_mul_f32" in isa and "v_add_f32" in isa
    assert "v_mfma" not in isa and "v_fma_f32" not in isa


def test_reject_cpu_projection():
    import torch

    from scripts.nano_prefill_loads import PLANS, launch

    assert len(PLANS) == len(set(PLANS))
    x = torch.empty((17, 3072), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        launch(x, x, PLANS[0])
