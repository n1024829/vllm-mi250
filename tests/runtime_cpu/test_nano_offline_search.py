"""Run all writer shapes on CPU using the actual pinned ROCm compiler and interpreter."""


def test_writer_grid():
    from vllm_cdna2.models.mistral5_nano.offline_search import screen

    report = screen(verify=True)
    assert report["evidence"] == "compile_and_interpret"
    assert not report["rejected"], report["rejected"]
    assert len(report["resources"]) == 14
    assert all(stats["vgpr"] > 0 for stats in report["resources"].values())
    assert all(stats["variants"] == 12 for stats in report["resources"].values())
    assert report["policy_pairs"] == 36
