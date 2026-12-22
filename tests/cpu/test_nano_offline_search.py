import pytest

from vllm_cdna2.models.mistral5_nano import fusion, run_4k
from vllm_cdna2.models.mistral5_nano import offline_search as search


def test_rankings_are_independent_and_reproducible():
    report = search.screen(2)
    assert report == search.screen(2)
    assert report["evidence"] == "geometry_only" and not report["device_execution"]
    assert report["shortlist"] == {"c1": ["b64w1", "b128w2"], "c4": ["b128w2", "b256w4"]}
    assert report["policy_pairs"] == 4
    assert [item["writer"] for item in report["trials"] if item["rows"] == 4] == [
        "control",
        "b128w2",
        "b256w4",
    ]
    for key, n in (("c1", 1), ("c4", 4)):
        ranked = report["rankings"][key]
        assert len(ranked) == len(fusion.WRITERS) == 14
        for row in ranked:
            config = fusion.WRITERS[row["writer"]]
            assert row["programs"] * config.block == n * 3072
            assert config.warps * 64 <= config.block
            assert not config.options()["enable_fp_fusion"]
    for bad in (0, 15):
        with pytest.raises(ValueError):
            search.screen(bad)


def test_verification_excludes_failed_candidates(monkeypatch):
    def checks():
        return {"b256w2": {"vgpr": 33}}, {"b64w1": "Interpreter mismatch"}, {"triton": "pinned"}

    monkeypatch.setattr(search, "verify_writers", checks)
    result = search.screen(verify=True)
    assert result["shortlist"] == {"c1": ["b256w2"], "c4": ["b256w2"]}
    assert result["rejected"] == checks()[1]
    assert result["policy_pairs"] == 1


def test_resource_checks_fail_closed():
    asm = """gfx90a
    .wavefront_size: 64
    .vgpr_count: 36
    .sgpr_count: 16
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 512"""
    assert search.inspect_assembly(asm) == dict(vgpr=36, sgpr=16, lds=512)
    for bad in (
        asm.replace("64", "32"),
        asm.replace("gfx90a", "gfx1201"),
        asm.replace("vgpr_count", "missing"),
        asm.replace("private_segment_fixed_size: 0", "private_segment_fixed_size: 16"),
        asm.replace("sgpr_spill_count: 0", "sgpr_spill_count: 1"),
    ):
        with pytest.raises(ValueError):
            search.inspect_assembly(bad)


def test_policy_is_explicit_and_qualification_stays_off():
    assert fusion.parse_policy(run_4k.ENV["VLLM_CDNA2_NANO_FUSION"]) == {}
    assert run_4k.ENV["VLLM_CDNA2_NANO_C4"] == "0"
    assert fusion.parse_policy("c4=b256w2,c1=b64w1") == {1: fusion.Writer(64, 1), 4: fusion.Writer(256, 2)}
    for bad in ("", "on", "c1=b64w2", "c4=b512w0", "c1=b64w1,c1=b256w2", "c2=b64w1", "c1=b64w1,"):
        with pytest.raises(ValueError):
            fusion.parse_policy(bad)
