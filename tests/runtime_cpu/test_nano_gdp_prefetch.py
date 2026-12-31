"""Compile the ordered six-matrix kernel for aligned and shifted BF16 pointers."""

import re

import pytest


@pytest.mark.parametrize("groups", [12, 16, 24, 32])
@pytest.mark.parametrize("aligned", [False, True])
def test_issued_reads(groups, aligned):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_gdp_prefetch import OPTIONS, WIDTH, _project

    signature = dict.fromkeys(("X", "Q", "Key", "V", "Beta", "Decay", "Gate"), "*u16")
    signature["Y"] = "*fp32"
    attrs = {(i,): [["tt.pointer_range", 32]] for i in range(8)}
    for index in range(0 if aligned else 7, 8):
        attrs[index,].append(["tt.divisibility", 16])
    source = ASTSource(fn=_project, signature=signature, constexprs=dict(K=WIDTH, GROUPS=groups), attrs=attrs)
    obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
    isa = obj.asm["amdgcn"]
    assert obj.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
    # Count reads issued before the first vector memory wait. A higher
    # count permits overlap but does not measure latency or bandwidth.
    before, wait, _ = isa.partition("vmcnt(")
    assert wait
    assert len(re.findall(r"^\s*global_load_ushort\s", before, re.M)) == groups
    assert len(re.findall(r"^\s*buffer_load_ushort\s", before, re.M)) >= groups - 2
    assert re.search(r"\.vgpr_spill_count:\s+0\b", isa)
    assert re.search(r"\.sgpr_spill_count:\s+0\b", isa)
    assert "mul_f32" in isa and "add_f32" in isa
    assert not re.search(r"^\s*v_(pk_)?(fma|mac|mad|dot|mfma)\S*f32", isa, re.M)


def test_control_only_on_cpu():
    import torch

    from scripts.nano_gdp_prefetch import WIDTH, launch

    x = torch.empty(1, WIDTH, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Expected one contiguous"):
        launch(x, (), 32)


@pytest.mark.parametrize("enabled", [False, True])
def test_one_row_dispatch_is_local(monkeypatch, enabled):
    from types import SimpleNamespace

    import torch

    from vllm_cdna2.models.mistral5_nano import short_gdp, short_gdp_prefetch
    from vllm_cdna2.models.mistral5_nano.short_graph import ShortGraph

    graph = ShortGraph(parallel=True, residual=True, stream=True, fold=True, gdp32=enabled)
    names = ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")
    prefix = graph.windows[0]
    bank = {prefix + k + ".weight": object() for k in names}
    x = torch.empty(1, short_gdp.WIDTH)
    y = torch.arange(sum(short_gdp.ROWS), dtype=torch.float32)[None, :]
    kernel = SimpleNamespace(n_spills=0)

    def launch(row, weights, *args):
        assert row is x and weights == list(bank.values())
        assert args == ((32,) if enabled else ())
        return y, kernel

    monkeypatch.setattr(short_gdp_prefetch if enabled else short_gdp, "launch", launch)
    with pytest.raises(RuntimeError, match="Unexpected"):
        graph.project(bank, prefix, x)
    graph.active = True
    parts = graph.project(bank, prefix, x)
    assert torch.equal(torch.cat(parts, dim=1), y.bfloat16())
    assert (graph.calls, graph.prefetch_calls) == (1, int(enabled))
    with pytest.raises(RuntimeError, match="Unexpected"):
        graph.project(bank, prefix, x)
