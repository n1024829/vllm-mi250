"""Compile one representative per load width without initializing a device."""

import re
from collections import Counter

import pytest


def check_ordered_isa(isa):
    """Check actual opcodes including gfx90a packed pairs of separate FP32 operations."""
    instructions = Counter(re.findall(r"^\s*(v_\w+)", isa, re.MULTILINE))
    arithmetic = {op: n for op, n in instructions.items() if "f32" in op or "mfma" in op}
    assert not any(re.match(r"v_(?:pk_)?(?:mfma|fma|mad|dot)", op) for op in arithmetic), arithmetic
    for op in ("mul", "add"):
        assert any(re.fullmatch(rf"v_(?:pk_)?{op}_f32(?:_e(?:32|64))?", name) for name in instructions), (
            arithmetic
        )
    return arithmetic


def test_separate_packed_arithmetic():
    control = "  v_pk_mul_f32 v[0:1], v[2:3], v[4:5]\n  v_add_f32_e32 v1, v0, v2"
    assert check_ordered_isa(control + "\nv_mad_u64_u32 v[0:1], s[0:1], v2, v3") == {
        "v_pk_mul_f32": 1,
        "v_add_f32_e32": 1,
    }
    check_ordered_isa("v_mul_f32_e64 v0, v1, v2\nv_pk_add_f32 v[0:1], v[2:3], v[4:5]")
    for extra in ("v_pk_fma_f32", "v_fmac_f32_e32", "v_mad_f32", "v_mfma_f32_32x32x8bf16_1k"):
        with pytest.raises(AssertionError):
            check_ordered_isa(control + "\n" + extra)
    with pytest.raises(AssertionError):
        check_ordered_isa("; v_mul_f32\nv_add_f32_e32")
    with pytest.raises(AssertionError):
        check_ordered_isa("v_pk_mul_f32")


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
    print(plan, check_ordered_isa(isa))


def test_reject_cpu_projection():
    import torch

    from scripts.nano_prefill_loads import PLANS, launch

    assert len(PLANS) == len(set(PLANS))
    x = torch.empty((17, 3072), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        launch(x, x, PLANS[0])
