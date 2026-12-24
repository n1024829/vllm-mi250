"""Reject dispatch drift, stale evidence and arithmetic mismatches."""

import pytest

from scripts.nano_graph_writer import compare


def receipt(rows, index):
    fused = index in (1, 2)
    counts = {str(n): 13 if n == rows else 0 for n in range(1, rows + 1)}
    return dict(
        launch=f"{index:032x}",
        writer="b128w2" if fused else "off",
        rows=rows,
        wheel="a" * 64,
        manifest="b" * 64,
        device="gfx90a",
        body=counts,
        head=counts.copy(),
        dispatch={str(rows): dict(warmup=72, capture=72, replay=936)} if fused else {},
        steps=[{"residual": "a" * 64, "state": "b" * 64, "routes": "d" * 64} for _ in range(14)],
        passes=["c" * 64] * 2,
    )


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "order",
        "launch",
        "wheel",
        "manifest",
        "head",
        "capture",
        "replay",
        "routes",
        "state",
        "residual",
    ],
)
def test_paired_writer_controls(rows, fault):
    records = [receipt(rows, index) for index in range(4)]
    if fault is None:
        assert compare(records)["exact_steps"] == 14
        return
    arm = records[2]
    if fault == "order":
        records.reverse()
        records[0], records[1] = records[1], records[0]
    elif fault == "launch":
        arm["launch"] = records[1]["launch"]
    elif fault in ("wheel", "manifest"):
        arm[fault] = "e" * 64
    elif fault == "head":
        arm["head"][str(rows)] -= 1
    elif fault in ("capture", "replay"):
        arm["dispatch"][str(rows)][fault] -= 1
    else:
        arm["steps"][-1][fault] = "f" * 64
    with pytest.raises(ValueError):
        compare(records)


def test_writer_campaign_dispatch_and_rollback(monkeypatch):
    import os
    from types import SimpleNamespace as NS

    from scripts import nano_c4_campaign as c

    monkeypatch.setattr(c.os, "environ", dict(os.environ))
    c.configure(4)
    with pytest.raises(ValueError, match="both"):
        c.campaign_policy("c1=b64w1", 4)
    value = "c1=b64w1,c4=b128w2"
    choices = c.campaign_policy(value, 4)
    assert os.environ["VLLM_CDNA2_NANO_GRAPH_WRITER"] == "1"
    g = NS(
        writers=choices,
        writer_counts={n: dict(warmup=72, capture=72, replay=144) for n in choices},
        body_replays={1: 2, 4: 2},
    )
    t = NS(decode_graph=g, fusion_calls={1: 0, 4: 0})
    assert c.writer_dispatch(t, choices) == g.writer_counts
    g.body_replays[4] += 1
    with pytest.raises(ValueError, match="writer dispatch"):
        c.writer_dispatch(t, choices)
    c.configure(2)
    assert not c.campaign_policy(value, 2)
    assert os.environ["VLLM_CDNA2_NANO_GRAPH_WRITER"] == "0"
    assert os.environ["VLLM_CDNA2_NANO_FUSION"] == "off"
    with pytest.raises(ValueError, match="Wrong graph"):
        c.writer_dispatch(t, {})
