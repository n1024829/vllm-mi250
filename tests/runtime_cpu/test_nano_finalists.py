"""Exercise the runner's actual kernel argument and grid binding on CPU."""

import os
import subprocess
import sys
from pathlib import Path


def test_component_binding():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=120,
    )


def interpret():
    import torch

    from vllm_cdna2.models.mistral5_nano.finalist_device import Fixture
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score
    from vllm_cdna2.models.mistral5_nano.ordered_device import _step
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    assert os.environ["TRITON_INTERPRET"] == "1"
    bf = torch.bfloat16
    case = Fixture(1, 16, lambda: None)
    keys = torch.zeros(3, 128)
    keys[:, 0] = 1
    values = torch.arange(1, 4, dtype=bf)[:, None].expand(3, 64).contiguous()
    state = torch.zeros(64, 128)
    for j in range(3):
        expected = torch.zeros_like(state)
        expected[:, 0] = j + 1
        state = case.add("gdp", _step, (1, 4), (state, keys, values, torch.ones(3)), expected, j, False)

    cache = torch.ones(1, 16, 512)
    lengths = torch.tensor([16], dtype=torch.int32)
    q = torch.ones(1, 1, 256, dtype=bf)
    case.add("score", _score, (1, 1), (q, cache), torch.full((1, 1, 16), 16.0), lengths, 16)
    prob = torch.full((1, 1, 16), 1 / 16)
    case.add("mix", _mix, (1, 1), (prob, cache), q.clone(), lengths, 16)
    weights = torch.full((2, 16, 16), 0x22, dtype=torch.uint8)
    weights[0].zero_()
    scales = torch.full((2, 16, 1), 127, dtype=torch.uint8)
    ids = torch.tensor([1, 0], dtype=torch.int32)
    for op, repeat in (("w1", 10), ("w2", 1)):
        x = torch.ones(2, 32, dtype=bf)
        ref = torch.zeros(2, 16, dtype=bf)
        ref[0] = 32
        case.add(op, _expert_four, (2, 16), (x, weights, scales, ids), ref, 32, 16, repeat)
    for waves, tile in ((1, 16), (2, 8)):
        settings = {op: dict(waves=waves, tile=tile) for op in ("gdp", "score", "mix", "w1", "w2")}
        case.bind(settings).check()


if __name__ == "__main__":
    interpret()
