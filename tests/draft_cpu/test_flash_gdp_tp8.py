import pytest
import torch

from vllm_cdna2.models.mistral5_flash import gdp_tp8 as tp


def test_reassemble_attention_weights():
    t = {
        "attention." + name: torch.arange(n * 16).view(n, 16)
        for name, n in (
            ("wq.weight", 5120),
            ("wk.weight", 15360),
            ("wv.weight", 7680),
            ("w_decay.weight", 40),
            ("w_beta.weight", 120),
        )
    }
    t["attention.wo.weight"] = torch.arange(16 * 2560).view(16, 2560)
    t["attention.decay.A_log"] = torch.arange(40)
    t["attention_norm.weight"] = torch.arange(5632)
    ranks = [tp.split(t, i) for i in range(8)]
    for key, value in t.items():
        if key == "attention_norm.weight":
            assert all(r[key] is value for r in ranks)
        elif key == "attention.wo.weight":
            assert torch.equal(torch.cat([r[key] for r in ranks], 1), value)
        else:
            width = len(value) // 8
            assert torch.equal(torch.cat([r[key][:width] for r in ranks]), value)
            assert all(not torch.count_nonzero(r[key][width:]) for r in ranks)
    for i in (0, 7):
        assert ranks[i]["attention.w_beta.weight"].shape == (16, 16)
        assert ranks[i]["attention.w_decay.weight"].shape == (8, 16)
    for i in (8, True, -1):
        with pytest.raises(ValueError):
            tp.split(t, i)


def test_local_history_preserves_independent_head_offsets():
    conv = torch.arange(3 * tp.gdp.CHANNELS).reshape(3, -1)
    ref = (torch.ones(1, 3, 8), conv, torch.arange(40))
    current = tp.local_state(ref, 3)
    assert current[1][0, 0] == 1920
    assert current[1][0, 640] == 5120 + 3 * 1920
    assert current[1][0, 640 + 1920] == 5120 + 15360 + 3 * 960
    assert current[2].tolist() == [15, 16, 17, 18, 19]
    assert tp.check_slice(current, ref, 3)["changed"] == 0
    with pytest.raises(ValueError):
        tp.check_slice(current, ref, 4)


def test_local_fusion_covers_all_channels():
    from vllm_cdna2.models.mistral5_flash.gdp_local import dimensions

    _, lock = tp.model.fixture("flash")
    layer = {
        k.removeprefix("layers.0."): torch.empty(m["shape"], device="meta", dtype=torch.bfloat16)
        for k, m in lock["ranges"].items()
        if k.startswith("layers.0.")
    }
    assert dimensions(layer) == (5, 3520)
    assert sum(tp.Sharded.parts) == 55 * 64
    key = "attention.wq.weight"
    with pytest.raises(ValueError):
        dimensions(layer | {key: layer[key][:-1]})
    with pytest.raises(ValueError):
        dimensions(layer | {key: layer[key].float()})
    del layer[key]
    with pytest.raises(ValueError):
        dimensions(layer)
