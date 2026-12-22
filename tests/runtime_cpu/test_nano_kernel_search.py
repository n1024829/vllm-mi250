"""Exercise real interpreter and compiler gates without opening a device."""

from vllm_cdna2.models.mistral5_nano.kernel_search import CHOICES, screen


def test_ordered_kernel_screen():
    report = screen(verify=True, radeon=True)
    assert report["evidence"] == "compile_and_interpret"
    compiled = report["resources"] | report["rejected"]
    assert compiled.keys() == CHOICES.keys()
    # A missing object or numerical mismatch is an error even for an alternate.
    assert sum(entry["objects"] for entry in compiled.values()) == 50
    for entry in report["resources"].values():
        assert 0 < entry["vgpr"] <= 256
        assert entry["spills"] == entry["scratch"] == 0
    assert report["gfx1201_compile_only"]["gdp-w1"]["objects"] == 3
    for result in report["rankings"].values():
        for entry in result["finalists"]:
            assert set(entry["plan"]) <= report["resources"].keys()
