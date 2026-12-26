"""R1.24 exercise the installed vLLM page and checkpoint interfaces."""

from importlib.metadata import version
from math import prod

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec, is_mamba_prefill_checkpoint_valid

from vllm_cdna2.models.mistral5_nano.integration import RecurrentLayer


@pytest.mark.parametrize("depth", [0, 1])
@pytest.mark.parametrize("padding", [0, 256])
def test_nano_recurrent_pages(depth, padding):
    layer = RecurrentLayer(depth)
    shapes, dtypes = layer.get_state_shape(), layer.get_state_dtype()
    sizes = [prod(s) * dt.itemsize for s, dt in zip(shapes, dtypes, strict=True)]
    stride = sum(sizes) + padding
    spec = MambaSpec(
        block_size=128, shapes=shapes, dtypes=dtypes, page_size_padded=stride, tp_replicated=True
    )
    assert spec.page_size_bytes == stride
    if version("vllm").split("+")[0] == "0.35.0":
        assert spec.real_page_size_bytes == sum(sizes)
        return
    raw = torch.full((3, 1, 1, stride), 17, dtype=torch.uint8)
    states = spec.split_states(raw)
    layer.kv_cache = states
    conv, memory = layer.pool()
    assert conv.shape == (3, 3 + depth, 16896)
    assert memory.shape == (3, 24, 64, 128)
    assert (conv.dtype, memory.dtype) == (torch.bfloat16, torch.float32)
    assert memory.data_ptr() - conv.data_ptr() == sizes[0]
    for i, state in enumerate((conv, memory)):
        raw.fill_(17)
        state[1].zero_()
        expected = torch.full_like(raw, 17)
        start = sum(sizes[:i])
        expected[1, ..., start : start + sizes[i]] = 0
        assert torch.equal(raw, expected)


def test_checkpoint_column_change():
    old = version("vllm").split("+")[0] == "0.35.0"
    extra = {"mamba_block_size": 128} if old else {}

    def valid(end, position):
        return is_mamba_prefill_checkpoint_valid(0, end, position, 16, checkpoint_alignment=16, **extra)

    assert valid(64, 32) == (not old)
    assert valid(256, 128)
    assert not valid(256, 129)
    assert not valid(256, 256)
