"""Compile the ordered six-matrix kernel for aligned and shifted BF16 pointers."""

import re

import pytest


@pytest.mark.parametrize("groups", [8, 16, 24, 32])
@pytest.mark.parametrize("aligned", [False, True])
def test_issued_reads(groups, aligned):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_verify_loads import OPTIONS, ROWS, WIDTH, _project

    signature = dict.fromkeys(("X", "Q", "Key", "V", "Beta", "Decay", "Gate"), "*u16")
    signature["Y"] = "*fp32"
    attrs = {(i,): [["tt.pointer_range", 32]] for i in range(8)}
    for index in range(0 if aligned else 7, 8):
        attrs[index,].append(["tt.divisibility", 16])
    source = ASTSource(
        fn=_project, signature=signature, constexprs=dict(K=WIDTH, M=sum(ROWS), GROUPS=groups), attrs=attrs
    )
    obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
    isa = obj.asm["amdgcn"]
    assert obj.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
    # Count reads issued before the first vector memory wait. A higher
    # count permits overlap but does not measure latency or bandwidth.
    before, wait, _ = isa.partition("vmcnt(")
    assert wait
    # Triton 3.9 can wait for input reads before issuing any weight reads.
    assert re.search(r"^\s*(?:buffer|global)_load_ushort\s", before, re.M)
    if triton.__version__ == "3.8.0":
        assert 8 <= len(re.findall(r"^\s*global_load_ushort\s", before, re.M)) <= groups
    assert len(re.findall(r"^\s*global_load_ushort\s", isa, re.M)) == groups
    assert len(re.findall(r"^\s*buffer_load_ushort\s", isa, re.M)) == 2 * groups
    assert re.search(r"\.vgpr_spill_count:\s+0\b", isa)
    assert re.search(r"\.sgpr_spill_count:\s+0\b", isa)
    assert "mul_f32" in isa and "add_f32" in isa
    assert not re.search(r"^\s*v_(pk_)?(fma|mac|mad|dot|mfma)\S*f32", isa, re.M)


def test_control_only_on_cpu():
    import torch

    from scripts.nano_verify_loads import WIDTH, launch

    x = torch.empty(2, WIDTH, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Expected two contiguous"):
        launch(x, (), 32)


def test_reject_invalid_operands(monkeypatch):
    import torch

    from scripts.nano_verify_loads import ROWS, WIDTH, launch

    # Exercise the metadata guards without allocating the six matrices.
    def tensor(rows):
        return torch.empty(rows, WIDTH, device="meta", dtype=torch.bfloat16)

    x = tensor(2)
    weights = [tensor(n) for n in ROWS]
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    for inputs, matrices in (
        (tensor(4)[::2], weights),
        (x.float(), weights),
        (x, weights[:-1]),
        (x, [tensor(2 * ROWS[0])[::2], *weights[1:]]),
        (x, [weights[0].float(), *weights[1:]]),
    ):
        with pytest.raises(ValueError, match="Expected two contiguous"):
            launch(inputs, matrices, 32)
