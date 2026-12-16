import pytest

from scripts.mini_completion import score


def test_distinct_outcomes():
    capped = score("discount", "30", "length", False, 0, 0, reviewed=True)
    assert capped["visible"] and capped["content"] and capped["capped"] and capped["no_calls"]
    assert not capped["symbol"] and not capped["natural"] and capped["valid_json"] is None
    other = score("edit", '{"x":1}', "stop", True, 1, 0, expected_json={"x":2})
    assert other["natural"] and other["valid_json"] and not other["exact_json"] and not other["no_calls"]
    assert score("lake", " ", "stop", True, 0, 0)["content"] is False
    assert score("sql", "SELECT COUNT(*) FROM orders;", "stop", True, 0, 0)["exact_hint"]
    assert not score("edit", "{", "stop", True, 0, 0, expected_json={})["valid_json"]
    with pytest.raises(ValueError):
        score("lookup", "", "stop", True, 0, 0)
