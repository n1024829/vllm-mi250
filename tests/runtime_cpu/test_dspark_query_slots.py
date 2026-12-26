from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.models.inkling2.backend import dspark


def test_draft_query_slots_follow_current_layer_and_forward(monkeypatch):
    slots = torch.tensor([7, -1, 9])
    context = SimpleNamespace(slot_mapping={"draft": slots, "other": slots + 1})
    monkeypatch.setattr(dspark, "get_forward_context", lambda: context)
    md = SimpleNamespace()
    actual = dspark._query_slots(md, "draft", 2)
    assert actual.data_ptr() == slots.data_ptr() and actual.tolist() == [7, -1]
    context.slot_mapping["draft"] = torch.tensor([4, 2])
    assert dspark._query_slots(md, "draft", 2).tolist() == [4, 2]
    assert dspark._query_slots(SimpleNamespace(slot_mapping=slots), "draft", 2).tolist() == [7, -1]
    with pytest.raises(KeyError):
        dspark._query_slots(md, "missing", 2)
    with pytest.raises(ValueError, match="Incomplete"):
        dspark._query_slots(md, "draft", 3)
    context.slot_mapping = [context.slot_mapping]
    with pytest.raises(ValueError, match="per-layer"):
        dspark._query_slots(md, "draft", 2)
