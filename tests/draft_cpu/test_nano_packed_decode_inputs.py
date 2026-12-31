"""Check the packed decode benchmark's page and guard contracts on CPU."""

from dataclasses import replace

import pytest

from scripts import nano_packed_decode as study


@pytest.mark.parametrize("width,length", [(128, 65), (2048, 4096)])
def test_packed_decode_inputs(width, length):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano.candidate import gather

    inputs = study.buffers(width, "cpu")
    pages, batch, q, ids, lut = inputs
    for reverse in (False, True):
        case = study.Case(width, length, reverse)
        study.populate(inputs, case)
        rows, live = gather(pages, batch, ids, 0, width)
        selected = case.selection()[: min(length, study.TOP)]
        assert ids[0].tolist() == list(case.selection())
        assert live.sum().item() == len(selected)
        assert torch.isfinite(cpu.unpack_rows(rows[live])).all()
        assert torch.all(pages.kv[0] == 255)
        assert torch.all(pages.kv[2] == 255)
        for i in (0, len(selected) - 1):
            slot = divmod(case.slot(selected[i]), study.PAGE)
            assert torch.equal(rows[0, i], pages.kv[slot])
    other = 128 if width == 2048 else 2048
    with pytest.raises(ValueError):
        study.populate(inputs, study.Case(other, 1))
    with pytest.raises(ValueError):
        study.launch(inputs, other, True)
    for bad in (
        (pages, replace(batch, slots=batch.slots.repeat(2)), q, ids, lut),
        (pages, batch, q.expand(2, 16, 256), ids, lut),
        (pages, batch, q, ids[:, :-1], lut),
    ):
        with pytest.raises(ValueError):
            study.launch(bad, width, True)
    pages.draft = True
    with pytest.raises(ValueError):
        study.launch(inputs, width, True)
