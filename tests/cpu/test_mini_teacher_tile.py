import pytest

from vllm_cdna2.models.inkling2_mini import probe_detail as probe


def test_teacher_geometry_is_diagnostic_only(monkeypatch):
    monkeypatch.delenv("VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC", raising=False)
    assert not probe.teacher_tile_enabled()
    for name in ("TEACHER_TILE", "UNSPLIT", "LAYER"):
        monkeypatch.setenv(f"VLLM_CDNA2_{name}_DIAGNOSTIC", "1")
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    with pytest.raises(ValueError):
        probe.teacher_tile_enabled()
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "untuned")
    assert probe.teacher_tile_enabled()
    monkeypatch.delenv("VLLM_CDNA2_UNSPLIT_DIAGNOSTIC")
    with pytest.raises(ValueError):
        probe.teacher_tile_enabled()
    args = dict(num_actual_tokens=1, max_seqlen_q=1, cu_seqlens_q=[0, 1], cache_seqlens=[133])
    assert probe.teacher_geometry(args) == dict(args, max_seqlen_q=144)
    assert args["max_seqlen_q"] == 1
    for invalid in (dict(num_actual_tokens=2), dict(max_seqlen_q=2), dict(max_seqlen_q=None)):
        with pytest.raises(ValueError):
            probe.teacher_geometry(args | invalid)


def test_all_recurrent_visits_and_positions_are_required():
    records = [
        dict(
            layer=i,
            loop_pass=p,
            stage="query_bound",
            rows=[dict(position=j, incremental=144, prefill=144) for j in range(2, 17)],
        )
        for p, indices in ((0, range(18)), (1, range(6, 18)), (2, range(6, 18)), (0, range(18, 24)))
        for i in indices
    ]
    probe.verify_teacher_tile(records)
    with pytest.raises(ValueError):
        probe.verify_teacher_tile(records[:-1])
    records[16]["rows"][3]["incremental"] = 1
    with pytest.raises(ValueError):
        probe.verify_teacher_tile(records)
