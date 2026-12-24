import pytest

from scripts.expert_screen import cases, paired, spec


@pytest.mark.parametrize("model", ["nano", "mini"])
def test_launch_matrix(model):
    for c in cases(model):
        for rows in c.rows:
            for width in (0, *c.widths):
                sig, constants, opts = spec(c, width, rows)
                assert constants["K"] == c.k and constants["N"] == c.n
                assert c.n % (width or 32) == 0 and not opts["enable_fp_fusion"]
                if model == "nano":
                    assert sig["Ids"] == "*i32" and constants["B"] == (width or 16)
                    assert constants["STORAGE"] == (32 if width else 0)
                else:
                    assert constants["LOADER"] == (3 if width else 2)
                    assert ("waves_per_eu" in opts) == (rows == 1)
                    assert constants["BN"] == (width or 32)
        with pytest.raises(ValueError):
            spec(c, 4, 1)


def test_order_and_verification():
    log = []

    def measure(key):
        log.append(key)
        return 2 if key == "A" else 1

    results = paired("A", "B", measure, lambda: log.append("V"))
    assert "".join(log) == "V" + "AB" * 5 + "BA" * 5 + "V"
    for order in ("AB", "BA"):
        assert results[order]["A"] == dict(median=2, low=2, high=2)
        assert results[order]["B"]["median"] == 1


def test_stop_on_bad_timing_or_mismatch():
    def mismatch():
        raise RuntimeError("mismatch")

    with pytest.raises(RuntimeError):
        paired(None, None, lambda _: pytest.fail("timed a mismatch"), mismatch)
    with pytest.raises(ValueError):
        paired(None, None, lambda _: float("nan"), lambda: None)
