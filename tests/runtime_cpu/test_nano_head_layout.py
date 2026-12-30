"""Verify lossless layout, narrow dispatch and one FP32 accumulator per logit."""

import re

import pytest


@pytest.mark.parametrize("outputs", [1, 2])
def test_order_and_storage(outputs):
    import torch

    from scripts.nano_head_layout import WIDTH, arrange, tile

    block = tile(outputs)
    weight = torch.arange(2 * block * WIDTH, dtype=torch.int32).short().view(torch.bfloat16)
    weight = weight.view(-1, WIDTH)
    before = weight.view(torch.int16).clone()
    packed = arrange(weight, outputs)
    assert packed.shape == (2, WIDTH, block) and packed.is_contiguous()
    assert packed.data_ptr() != weight.data_ptr() and packed.nbytes == weight.nbytes
    assert torch.equal(before, weight.view(torch.int16))
    for j in (0, 1, WIDTH - 1):
        assert torch.equal(packed[:, j].view(torch.int16).flatten(), before[:, j])
    assert torch.equal(packed.view(torch.int16).transpose(1, 2).reshape_as(before), before)


def test_invalid_layouts():
    import torch

    from scripts.nano_head_layout import WIDTH, arrange, launch

    w = torch.zeros(128, WIDTH, dtype=torch.bfloat16)
    for invalid in (False, 1.0, 3):
        with pytest.raises(ValueError):
            arrange(w, invalid)
    for bad in (w[:0], w[:65], w[:64], w.float(), w[:, :-1], w.T, w[0]):
        with pytest.raises(ValueError):
            arrange(bad, 2)
    for reads in (False, 16.0, 8, 16, 32):
        with pytest.raises(ValueError):
            launch(w[:1], arrange(w, 1), 1, reads)


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("reads", [16, 32])
def test_head_isa(block, reads):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_head_layout import OPTIONS, WIDTH, _head

    src = ASTSource(
        fn=_head,
        signature=dict(X="*u16", W="*u16", Y="*fp32"),
        constexprs=dict(K=WIDTH, BLOCK=block, READS=reads),
        attrs={(i,): [["tt.pointer_range", 32], ["tt.divisibility", 16]] for i in range(3)},
    )
    obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
    isa = obj.asm["amdgcn"]
    assert obj.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
    for name in ("vgpr", "sgpr"):
        assert re.search(rf"\.{name}_spill_count:\s+0\b", isa)
    assert re.search(r"\.amdhsa_float_denorm_mode_32\s+3\b", isa)
    weight = "buffer_load_ushort" if block == 64 else "buffer_load_dword"
    op = "v_fmac_f32_e32" if block == 64 else "v_pk_fma_f32"
    assert len(re.findall(rf"^\s*{weight}\s", isa, re.M)) == reads
    assert len(re.findall(rf"^\s*{op}\s", isa, re.M)) == reads
    assert not re.search(r"^\s*v_(?:pk_)?(?:add|dot|mfma|mul)\S*f32", isa, re.M)
