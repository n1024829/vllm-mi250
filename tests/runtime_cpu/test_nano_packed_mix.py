"""Check the code generated for CDNA2 and the scope of the study."""

import re
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("unroll", [8, 16, 32])
def test_full_mix_isa(unroll):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_packed_mix import OPTS, _mix

    src = ASTSource(
        fn=_mix,
        signature=dict(A="*fp32", B="*fp32", Out="*bf16", Lengths="*i32"),
        constexprs=dict(U=unroll),
        attrs={(i,): [["tt.pointer_range", 32], ["tt.divisibility", 16]] for i in range(4)},
    )
    obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=OPTS)
    isa = obj.asm["amdgcn"]
    assert obj.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
    for name in ("vgpr", "sgpr"):
        assert re.search(rf"\.{name}_spill_count:\s+0\b", isa)
    assert not re.search(r"\b(?:fmul|fadd|fsub) (?:fast|contract|reassoc)\b", obj.asm["llir"])
    chains = re.findall(r"^\s*v_fmac_f32_e32 (v\d+),", isa, re.M)
    # The full case must still have a long, serial FMA chain, in addition to
    # the fallback that handles the paired reductions on short histories.
    assert len(chains) > unroll
    assert any(len(set(chains[i : i + unroll])) == 1 for i in range(len(chains) - unroll + 1))


@pytest.mark.parametrize("unroll", [8, 16, 32])
def test_mix_only_and_restore(monkeypatch, unroll):
    from scripts import nano_packed_mix as m

    score, mix = MagicMock(), MagicMock()
    monkeypatch.setattr(m, "original", score)
    monkeypatch.setattr(m.attention, "_product", score)
    monkeypatch.setattr(m, "_mix", mix)
    args = tuple(object() for _ in range(4))
    with pytest.raises(RuntimeError, match="abort capture"), m.selected(unroll):
        product = m.attention._product
        product[1, 16, 32](*args, 2048, True, **m.OPTS)
        product[1, 16, 4](*args, 2048, False, **m.OPTS)
        with pytest.raises(ValueError), m.selected(unroll):
            pass
        for grid, width in [((1, 16, 4), 128), ((4, 16, 4), 2048), ((1, 16, 8), 2048)]:
            with pytest.raises(ValueError):
                product[grid](*args, width, False, **m.OPTS)
        raise RuntimeError("abort capture")
    assert m.attention._product is score
    score.__getitem__.assert_called_once_with((1, 16, 32))
    score.__getitem__.return_value.assert_called_once_with(*args, 2048, True, **m.OPTS)
    mix.__getitem__.assert_called_once_with((1, 16, 4))
    mix.__getitem__.return_value.assert_called_once_with(*args, unroll, **m.OPTS)
    for invalid in (0, True, 8.0, 64):
        with pytest.raises(ValueError), m.selected(invalid):
            pass
