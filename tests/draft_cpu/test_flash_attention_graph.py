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


def test_flash_reference_includes_configured_rms_epsilon():
    from vllm_cdna2.models.mistral5 import mistral5 as model
    from vllm_cdna2.models.mistral5_flash.attention_graph import KEY, reference

    cfg = model.fixture("flash")[0]["config"]
    # Small residual width with the real query and cache layouts.
    t = {
        KEY + ".reader.read_logit": torch.zeros(3),
        KEY + ".writer.write_logit": torch.zeros(3),
        KEY + ".writer.discount.retention_logit": torch.zeros(3),
        "attention_norm.weight": torch.ones(4),
        "attention.indexer.k_norm.weight": torch.ones(128),
        "attention.indexer.k_norm.bias": torch.zeros(128),
    }
    for k, n in (("wq", 8192), ("wk", 256), ("wv", 256), ("indexer.wk", 128)):
        t["attention." + k + ".weight"] = torch.ones(n, 4).bfloat16()
    t["attention.wo.weight"] = torch.zeros(4, 8192).bfloat16()
    streams = torch.full((1, 3, 4), 0.001, dtype=torch.bfloat16)
    cache = []
    q, _, _, y, out = reference(streams, t, cfg, cache)
    other = reference(streams, t, cfg | {"norm_eps": 1e-3}, cache)
    assert q.shape == y.shape == (32, 256) and out.shape == streams.shape
    assert len(cache) == 2 and not torch.equal(q, other[0])
