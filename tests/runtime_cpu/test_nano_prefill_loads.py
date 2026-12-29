"""Compile the selected ordered load path without initializing a device."""

import re
from collections import Counter

import pytest


def check_ordered_isa(isa):
    """Check actual opcodes including gfx90a packed pairs of separate FP32 operations."""
    instructions = Counter(re.findall(r"^\s*(v_\w+)", isa, re.MULTILINE))
    arithmetic = {op: n for op, n in instructions.items() if "f32" in op or "mfma" in op}
    assert not any(re.match(r"v_(?:pk_)?(?:mfma|fma|mac|mad|dot)", op) for op in arithmetic), arithmetic
    for op in ("mul", "add"):
        assert any(re.fullmatch(rf"v_(?:pk_)?{op}_f32(?:_e(?:32|64))?", name) for name in instructions), (
            arithmetic
        )
    return arithmetic


def check_qkv_counts(isa):
    """Count both lanes of each packed instruction in the selected single-loop body."""
    arithmetic = check_ordered_isa(isa)
    for op, expected in (("mul", 32), ("add", 39)):
        total = sum(
            n * (2 if name.startswith("v_pk_") else 1)
            for name, n in arithmetic.items()
            if re.fullmatch(rf"v_(?:pk_)?{op}_f32(?:_e(?:32|64))?", name)
        )
        assert total == expected, arithmetic


def test_separate_packed_arithmetic():
    control = "  v_pk_mul_f32 v[0:1], v[2:3], v[4:5]\n  v_add_f32_e32 v1, v0, v2"
    assert check_ordered_isa(control + "\nv_mad_u64_u32 v[0:1], s[0:1], v2, v3") == {
        "v_pk_mul_f32": 1,
        "v_add_f32_e32": 1,
    }
    check_ordered_isa("v_mul_f32_e64 v0, v1, v2\nv_pk_add_f32 v[0:1], v[2:3], v[4:5]")
    for extra in (
        "v_pk_fma_f32",
        "v_fmac_f32_e32",
        "v_mad_f32",
        "v_mac_f32_e32",
        "v_mac_f32_e64",
        "v_mfma_f32_32x32x8bf16_1k",
    ):
        with pytest.raises(AssertionError):
            check_ordered_isa(control + "\n" + extra)
    with pytest.raises(AssertionError):
        check_ordered_isa("; v_mul_f32\nv_add_f32_e32")
    with pytest.raises(AssertionError):
        check_ordered_isa("v_pk_mul_f32")


def test_missing_or_extra_arithmetic():
    ops = ["v_pk_mul_f32"] * 16 + ["v_pk_add_f32"] * 16 + ["v_add_f32_e32"] * 7
    check_qkv_counts("\n".join(ops))
    for edit in (ops[1:], ops[:-1], [*ops, "v_pk_add_f32"]):
        with pytest.raises(AssertionError):
            check_qkv_counts("\n".join(edit))


def test_ordered_loads_gfx90a():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv_qkv

    source = ASTSource(
        fn=ordered_mv_qkv,
        signature=dict(X="*u16", W="*u16", Y="*fp32", M="i32", T="i32"),
        constexprs=dict(K=3072, R=16),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("hip", "gfx90a", 64),
        options=dict(num_warps=4, num_stages=2, enable_fp_fusion=False),
    )
    check_qkv_counts(compiled.asm["amdgcn"])


def test_reject_cpu_projection():
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import project

    x = torch.empty((17, 3072), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        project(x, x, tile_tokens=16, qkv=True)
