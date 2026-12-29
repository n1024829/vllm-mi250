"""Compile the ordered six-matrix kernel for aligned and shifted BF16 pointers."""

import re

import pytest


@pytest.mark.parametrize("columns", [16, 32])
@pytest.mark.parametrize("aligned", [False, True])
def test_loads(columns, aligned):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_wave_load import OPTIONS, WIDTH, _project

    signature = dict.fromkeys(("X", "Q", "Key", "V", "Beta", "Decay", "Gate"), "*u16")
    signature["Y"] = "*fp32"
    attrs = {(i,): [["tt.pointer_range", 32]] for i in range(8)}
    for index in range(0 if aligned else 7, 8):
        attrs[index,].append(["tt.divisibility", 16])
    source = ASTSource(
        fn=_project, signature=signature, constexprs=dict(K=WIDTH, COLUMNS=columns), attrs=attrs
    )
    obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
    isa = obj.asm["amdgcn"]
    assert obj.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
    assert "mul_f32" in isa and "add_f32" in isa
    assert not re.search(r"^\s*v_(pk_)?(fma|mac|mad|dot|mfma)\S*f32", isa, re.M)


def test_control_only_on_cpu():
    import torch

    from scripts.nano_wave_load import WIDTH, launch

    x = torch.empty(1, WIDTH, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Expected one contiguous"):
        launch(x, (), 32)
