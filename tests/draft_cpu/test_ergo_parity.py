"""No downloads, GPU runtime or real receipts required."""

import pytest
import torch

from vllm_cdna2.io import save, sha
from vllm_cdna2.models.ergo import ergo_parity as probe
from vllm_cdna2.models.ergo.tiny_ergo_reference import moe


def test_wave_reduction_distinguishes_row_and_wave_boundaries():
    # Non-associative cancellation. 2**26 swallows one unit in FP32.
    x = torch.zeros(5, 128)
    for row, distance in enumerate((8, 16, 32, 64, 1)):
        x[row, 0] = 2**26
        x[row, distance] = -(2**26)
        x[row, 2] = 1
    assert probe.wave_sum(x).flatten().tolist() == [1, 0, 0, 0, 0]
    assert probe.halves(x).flatten().tolist() == [1, 1, 1, 1, 0]
    with pytest.raises(ValueError):
        probe.wave_sum(x[:, :64])
    with pytest.raises(ValueError):
        probe.wave_sum(x.double())


def test_adjacent_pairs_keep_the_bf16_boundary():
    # ((1 + 0) + (big - big)) differs from (((1 + 0) + big) - big).
    x = torch.tensor([[1, 0, 2**26, -(2**26)]], dtype=torch.bfloat16)
    w = torch.ones(4, 2, dtype=x.dtype)
    w[0, 1] = -2
    assert probe.grouped_dot(x, w, pairs=True).tolist() == [[1, -2]]
    assert probe.grouped_dot(x, w, pairs=False).tolist() == [[0, 0]]


def test_routed_combine_rounds_only_after_all_gains():
    norm = torch.tensor([[[2**26], [1], [-(2**26)], [0], [0], [0], [0], [0]]], dtype=torch.bfloat16)
    gamma = torch.ones(1, 8)
    order = torch.arange(8).reshape(1, -1)
    assert probe.serial_sum(norm, gamma, order).item() == 0
    assert probe.serial_sum(norm, gamma, order[:, [0, 2, 1, 3, 4, 5, 6, 7]]).item() == 1


def test_projection_uses_each_experts_own_slot():
    bank = torch.stack([torch.eye(128), -torch.eye(128)]).bfloat16()
    x = torch.arange(1, 129).bfloat16().expand(2, 128)
    slots = torch.tensor([[1, 0], [0, 1]])
    out = probe.project(x[:, None], bank, slots, probe.wave_sum)
    assert torch.equal(out, x[:, None] * (1 - slots[:, :, None] * 2).bfloat16())
    assert torch.equal(probe.project(out, bank, slots, probe.wave_sum), x[:, None].expand_as(out))
    reduced = probe.normalize(torch.zeros_like(out), torch.ones_like(out), probe.wave_sum)
    assert reduced.count_nonzero().item() == 0


def test_fp64_dot_compares_only_changed_values():
    a = torch.tensor([[1, 1, 1, 2]], dtype=torch.bfloat16)
    b = torch.full_like(a, 2)
    weight = torch.tensor([[1.0, 2.0, 1.5, 99.0]])
    got = probe.difference(a, b, (torch.ones(1, 1), weight, None))
    assert got == dict(count=4, differing=3, max_abs=1.0, model_closer=1, cpu_closer=1, ties=1)
    for invalid in (a.float(), a.T, torch.full_like(a, float("nan"))):
        with pytest.raises(ValueError):
            probe.difference(a, invalid)


def test_drift_receipt_requires_original_digest_and_complete_inventory(tmp_path, monkeypatch):
    records = [dict(case=c, stage=s) for c in probe.CASES for s in probe.STAGES]
    path = tmp_path / "history.json"

    def fixture(rows):
        save(path, dict(reference="ref", original_status="failed", checks=rows))
        monkeypatch.setattr(probe, "DRIFT_SHA256", sha(path))

    fixture(records)
    assert len(probe.read_history(path, "ref")) == 63
    assert probe.read_history(None, "ref") == {}
    with pytest.raises(ValueError):
        probe.read_history(path, "stale")
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        probe.read_history(path, "ref")
    for rows in (records[:-1], records + records[:1], records[:-1] + records[:1]):
        fixture(rows)
        with pytest.raises(ValueError):
            probe.read_history(path, "ref")


def test_synthetic_end_to_end_and_export():
    # All eight experts are selected with distinct scores and scales.
    g = torch.Generator().manual_seed(210)
    x = torch.randint(-3, 4, (3, 128), generator=g).bfloat16()
    w = {
        "gate_kernel": torch.zeros(128, 8),
        "router_bias": torch.arange(8).float(),
        "expert_output_norm.scale": torch.arange(1, 9).float()[:, None].expand(8, 128) / 8,
        "shared_expert_output_norm.scale": torch.ones(128),
    }
    decoded = {}
    for key in ("up_proj", "down_proj"):
        w[key] = torch.randint(0, 256, (8, 128, 64), dtype=torch.uint8, generator=g)
        w[key + "_scale"] = torch.full((8, 128, 4), 122, dtype=torch.uint8)
        w["shared_" + key] = torch.eye(128, dtype=torch.bfloat16)
        decoded[key] = probe.unpack(w[key], w[key + "_scale"])
    expected = moe(x, w | decoded)
    archive = {}
    result = probe.evaluate_case("test", expected, w, {}, archive)
    assert len(result["variants"]) == 4
    assert all(set(stages) == set(probe.STAGES) for stages in result["variants"].values())
    assert archive["test.routes"].shape == (len(result["exported_rows"]), 8)
    assert archive["test.x"].dtype.name == "uint16"
    assert (
        archive["test.routes"].tolist()
        == expected["ids"].gather(1, expected["reduction_order"])[result["exported_rows"]].tolist()
    )
    with pytest.raises(ValueError, match="CPU reference changed"):
        probe.evaluate_case("test", dict(expected, mlp=expected["mlp"] + 1), w, {}, {})
