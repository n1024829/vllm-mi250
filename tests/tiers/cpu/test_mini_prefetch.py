"""Offline checks for prefetch code generation and standalone component fixtures."""

import ast
from collections import Counter

import pytest

from scripts.prefetch_bench import plans, route
from scripts.prefetch_variants import generate, section


def test_generate_checked_components(parity, tmp_path):
    ops = tmp_path / "cdna2_inkling" / "ops"
    ops.mkdir(parents=True)
    for name in ("cdna2", "loop", "linear", "attention"):
        (ops / (name + ".py")).write_text(parity["ops/" + name + ".py"], encoding="utf8")
    code = generate(tmp_path)
    compile(code, "components.py", "exec")
    assert {node.names[0].name for node in ast.parse(code).body if isinstance(node, ast.Import)} == {
        "triton",
        "triton.language",
    }
    for form in ("pair", "single"):
        for fmt in ("int", "lut"):
            name = f"_{form}_{fmt}"
            assert "next_raw" not in section(code, name)
            body = section(code, name + "_next")
            assert body.index("next_raw = tl.load(wp)") < body.index("for start in range")
            assert body.index("next_scale = tl.load(sp + future") < body.index("acc = tl.dot")
            assert "valid_w, other=0" in body and "valid_s, other=0" in body
            assert "K % BK == 0" in body
            if form == "pair":
                assert body.index("if width == 1:") < body.index("next_raw")
                assert body.count("tl.dot(") == 2
    for mode in ("page", "kv"):
        body = section(code, "_ahead_" + mode)
        assert "n_first + (i + 1) * step" in body
        assert body.count("ahead_keys < hi") == 2
        assert body.count("table + ahead_keys // PAGE, ahead_key_valid") == 2
        assert ("v = ahead_v" in body) == (mode == "kv")
    (ops / "attention.py").write_text(parity["ops/attention.py"] + "\n", encoding="utf8")
    with pytest.raises(ValueError, match="Changed Mini source"):
        generate(tmp_path)


@pytest.mark.parametrize("tokens", [5, 8, 10, 16, 256, 512])
def test_component_fixture(tokens):
    slots, owners, end, widths = route(tokens)
    assert len(owners) == len(widths) == (tokens * 8 if tokens <= 16 else {256: 248, 512: 376}[tokens])
    hits = Counter()
    for i, width in enumerate(widths):
        assert width in (0, 1, 2)
        for tile in range(i, i + width):
            assert owners[i] == owners[tile] >= 0 and tile * 16 < end[0]
            hits.update(r for r in slots[tile * 16 : tile * 16 + 16] if r != tokens * 8)
    assert hits == Counter(range(tokens * 8))
    assert (2 in widths) == (tokens >= 256)


def test_jobs_skip_spills_and_unchanged_text():
    class Screen(dict):
        def __missing__(self, key):
            return {"spill": "_s3" in key, "stats": {"text_sha256": key.replace("_s2", "_s1")}}

    jobs = plans(Screen())
    assert jobs[0]["candidate"] == ["plan_376", "nv13_pair_int_next", "nv2_pair_int_next"]
    assert all(not any("_s3" in k for k in job["candidate"]) for job in jobs)
    assert not any(j["candidate"] == ["mx13_single_lut_s2", "mx2_single_lut_s2"] for j in jobs)
