"""Check the real Triton writer under CPU interpretation in a fresh process."""

import json
import os

from vllm_cdna2.models.mistral5_nano.fusion import WRITERS


def check(writer):
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("Writer oracle requires TRITON_INTERPRET=1")
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write
    from vllm_cdna2.models.mistral5_nano.ordered_writer import residual_write

    # Exact powers of two and small integers keep BF16 stores exact even
    # with the interpreter's truncation. Include cancellation and signed inputs.
    gains = torch.tensor([[0.5, 1.0, 1.5], [1.0, 0.5, 1.0]])
    for rows in (1, 4):
        x = torch.arange(rows * 3 * 3072).reshape(rows, 3, 3072)
        dense = (x % 31 - 15).bfloat16()
        for expanded in (False, True):
            streams = dense[:, 0].contiguous()[:, None].expand_as(dense) if expanded else dense
            for dtype in (torch.bfloat16, torch.float32):
                update = (x[:, 0] % 23 - 11).to(dtype).contiguous()
                expected = write(streams, update, gains)
                out = torch.full_like(dense, float("nan"))
                residual_write[(rows, 3072 // writer.block)](
                    streams, update, gains, out, BLOCK=writer.block, EXPANDED=expanded, **writer.options()
                )
                if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
                    return False
    return True


if __name__ == "__main__":
    print(json.dumps({name: check(writer) for name, writer in WRITERS.items()}))
