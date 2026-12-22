import pytest
import torch

from scripts import mi210_nano_writers as probe
from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write


@pytest.mark.parametrize("rows", [1, 4])
def test_reference_and_corruption(rows):
    seen = []

    def launch(x, u, g, *, writer):
        seen.append((x.stride(1) == 0, u.dtype))
        result = write(x, u, g)
        assert result[0, 0, :4].tolist() == [1, 1 + 1 / 64, 0, 0.5]
        if len(seen) == 8:
            result[-1, 2, -1] = torch.nan
        return result

    writer = probe.fusion.WRITERS["b256w2"]
    assert probe.compare(torch, launch, writer, rows, "cpu") is None
    assert seen == [(e, d) for e in (False, True) for d in (torch.bfloat16, torch.float32)]
    diff = probe.compare(torch, launch, writer, rows, "cpu")
    assert diff["words"] == 1 and diff["first"] == [rows - 1, 2, 3071]


def test_require_matching_offline_verification():
    report = probe.offline_search.screen()
    with pytest.raises(ValueError, match="CPU screen"):
        probe.validate(report)
    report["evidence"] = "compile_and_interpret"
    with pytest.raises(ValueError, match="CPU screen"):
        probe.validate(report)
    for stats in report["resources"].values():
        stats.update(variants=12, vgpr=32)
    probe.validate(report)
    report["shortlist"]["c4"].reverse()
    with pytest.raises(ValueError, match="shortlist"):
        probe.validate(report)
    report["sources"]["fusion.py"] = "stale"
    with pytest.raises(ValueError, match="CPU screen"):
        probe.validate(report)
