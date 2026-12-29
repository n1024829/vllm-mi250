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
    _panels[(1, 2)](inputs, packed, out, t, n, k, 320, 224, 16, 32)
    assert torch.equal(out[:t].view(torch.int32), expected.view(torch.int32))
    assert out[t].isnan().all()
