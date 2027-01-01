"""Small independent E4M3 and accumulation oracle for the Nano prefill study."""

import os
import subprocess
import sys
from pathlib import Path


def test_cold_panels_interpreter():
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": pythonpath},
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    import torch

    from scripts.nano_cold_panels import _pack, _panels

    assert os.environ["TRITON_INTERPRET"] == "1"
    torch.manual_seed(169)
    t, n, k = 3, 64, 768
    x = torch.randn(t, k).bfloat16()
    codes = torch.randint(121, 131, (n, k // 32), dtype=torch.uint8)
    raw = torch.randint(0, 127, (n, k), dtype=torch.uint8) | (
        torch.randint(0, 2, (n, k), dtype=torch.uint8) << 7
    )
    w = raw.view(torch.float8_e4m3fn).float() * torch.exp2(codes.float() - 127).repeat_interleave(32, dim=1)
    packed = torch.empty((k // 4, n, 4), dtype=x.dtype)
    _pack[(1, k // 32)](raw, codes, packed, n, k)
    assert torch.equal(packed.transpose(0, 1).reshape(n, k).float().view(torch.int32), w.view(torch.int32))
    expected = torch.zeros(t, n)
    for start, stop in ((0, 320), (320, 544), (544, 768)):
        part = torch.zeros_like(expected)
        for i in range(start, stop):
            part += w[:, i] * x[:, i, None].float()
        expected += part
    inputs = x.view(t, k // 4, 4).transpose(0, 1).contiguous()
    out = torch.full((t + 1, n), float("nan"))
    for width in (16, 32):
        out.fill_(float("nan"))
        _panels[(1, n // width)](inputs, packed, out, t, n, k, 320, 224, 16, width)
        assert torch.equal(out[:t].view(torch.int32), expected.view(torch.int32))
        assert out[t].isnan().all()


def test_installed_signed_isa():
    import re

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano import signed_panels as panels
    from vllm_cdna2.models.mistral5_nano.ordered_panel import panel_sizes

    def build(fn, signature, **constants):
        src = ASTSource(fn=fn, signature=signature, constexprs=constants)
        compiled = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=panels.OPTIONS)
        isa = compiled.asm["amdgcn"]
        assert compiled.asm["hsaco"] and re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
        assert not re.search(r"^\s*v_(pk_)?(fma|mac|mad|dot|mfma)\S*f32", isa, re.M)
        if fn is panels._panels:
            assert "mul_f32" in isa and "add_f32" in isa

    for n, k in panels.SHAPES:
        build(panels._pack, dict(W="*u8", S="*u8", Out="*bf16"), N=n, K=k)
        tail = panel_sizes(k)[-1]
        for output in ("*fp32", "*bf16"):
            build(
                panels._panels,
                dict(A="*bf16", W="*bf16", Out=output, T="i32"),
                N=n,
                K=k,
                PREFIX=k - 2 * tail,
                TAIL=tail,
                BT=16,
                BN=16,
            )
