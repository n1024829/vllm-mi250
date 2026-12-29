import torch

from vllm_cdna2.models.mistral5_flash.attention_graph import PAGE, write_expected
from vllm_cdna2.models.mistral5_nano import sparse


def test_flash_page_encoding_and_isolation():
    gen = torch.Generator().manual_seed(242)
    raw = torch.zeros((2, PAGE, 660), dtype=torch.uint8)
    expected = sparse.Paged(raw.clone(), False)
    actual = sparse.Paged(raw.clone(), False)
    for slot, pos in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 1)):
        key = torch.randn((1, 128), generator=gen).bfloat16()
        kv = torch.randn((1, 512), generator=gen).bfloat16()
        m = sparse.Batch(
            torch.arange(2, dtype=torch.int32)[:, None],
            torch.tensor([slot * PAGE + pos]),
            torch.tensor([slot], dtype=torch.int32),
            torch.tensor([pos + 1], dtype=torch.int32),
            PAGE,
        )
        actual.write(m, key, kv)
        write_expected(expected, slot, pos, key, kv)
        assert torch.equal(actual.cache, expected.cache)
