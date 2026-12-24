import pytest

from scripts.nano_roofline import MEASURED_TPS, predict, scenario


@pytest.mark.parametrize("device", MEASURED_TPS)
def test_reproduce_only_anchor(device):
    row = predict(device, 1, 4096)
    assert row["projected_aggregate_tps"] == pytest.approx(MEASURED_TPS[device])
    assert row["ideal_ms"] == max(row["compute_ms"], row["hbm_ms"])
    assert row["total_parameters"] == 95_192_439_007
    assert row["weight_bytes"] == 56_717_418_942
    assert row["cache_bytes"] == 8 * 1408 * 5280
    assert row["unpacked_values_per_rank"] == 28 * 10 * 2 * 768 * 4096
    assert row["traffic_bytes"]["expert_scales"] == 28 * 10 * 2 * 768 * 4096 // 32


@pytest.mark.parametrize("users", [1, 2, 4, 8, 16, 32])
def test_tp2_only_shards_routed_experts(users):
    a, b = [scenario("MI250", users, 2048, tp=tp) for tp in (1, 2)]
    assert a["weight_bytes"] - b["weight_bytes"] == 28 * 512 * 2 * 4096 * 768 * 17 // 64
    assert b["cache_bytes"] == a["cache_bytes"]
    assert b["collective_bytes"] == 28 * users * 10 * 768 * 4
    assert a["collective_bytes"] == a["collective_ms"] == 0
    assert b["traffic_bytes"]["dense"] == a["traffic_bytes"]["dense"]
    assert b["collective_ms"] == pytest.approx(28 * 0.005 + b["collective_bytes"] / 1e8)


def test_index_growth_continues_after_selection_saturates():
    a, b, c = [scenario("MI210", 4, n)["traffic_bytes"] for n in (2048, 2049, 4096)]
    assert b["sparse"] - a["sparse"] == 4 * 8 * 2049 * 132
    assert c["sparse"] - b["sparse"] == 4 * 8 * (4096 - 2049) * 132
    assert a["recurrent"] == b["recurrent"]


@pytest.mark.parametrize(
    "context,width,reads,lanes",
    [
        (128, 128, 0, 0),
        (129, 2048, 0, 0),
        (2048, 2048, 0, 0),
        (2049, 2048, 2049, 4096),
        (4097, 2048, 4097, 4104),
    ],
)
def test_ordered_graph_and_index_boundaries(context, width, reads, lanes):
    row = scenario("MI210", 1, context)
    assert row["attention_width"] == width
    assert row["index_rows_read"] == reads
    assert row["index_lanes"] == lanes
    assert row["traffic_bytes"]["sparse"] == 8 * (reads * 132 + width * 528 + 660)
    if context == 129:
        assert scenario("MI210", 2, context)["attention_width"] == 256


def test_assumptions_and_capacity():
    a, b, c = [predict("MI210", 16, 4096, reuse=r) for r in ("shared", "uniform", "serial")]
    assert a["projected_step_ms"] < b["projected_step_ms"] < c["projected_step_ms"]
    assert a["unpacked_values_per_rank"] == c["unpacked_values_per_rank"]
    extra = predict("MI210", 16, 4096, launches=200, launch_us=5)
    assert extra["projected_step_ms"] == pytest.approx(b["projected_step_ms"] + 1)
    assert predict("MI250", 32, 262144)["projected_step_ms"] is None
    assert predict("MI250", 1, 4096, reserve_gib=12)["projected_aggregate_tps"] is None


@pytest.mark.parametrize(
    "kw",
    [dict(tp=3), dict(reuse="unknown"), dict(link_gbs=0), dict(launch_us=float("nan")), dict(reserve_gib=-1)],
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        predict("MI210", 1, 4096, **kw)
