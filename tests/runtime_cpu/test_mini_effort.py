"""Cross the actual Mini request model with each inert tool mode and effort."""

from copy import deepcopy

import pytest

from tests.helpers.mini_cases import CHOICES, fixtures
from tests.helpers.mini_effort import EFFORT, END, SYSTEM, TEXT, USER, effective, render, verify
from tests.runtime_cpu.test_inkling_renderer import FakeInkling2HfTokenizer


class Tokenizer(FakeInkling2HfTokenizer):
    def decode(self, ids):
        return "".join(map(chr, ids))


@pytest.fixture(scope="module")
def archive():
    return fixtures()


@pytest.mark.parametrize("mode", CHOICES)
@pytest.mark.parametrize("effort", EFFORT)
def test_effort_and_tools(mode, effort, archive):
    body = deepcopy(archive["tool/" + mode])
    if effort is None:
        del body["reasoning_effort"]
    else:
        body["reasoning_effort"] = effort
    tokenizer = Tokenizer()
    ids = render(body, tokenizer)
    assert verify(body, tokenizer, ids)["effective"] == EFFORT[effort]
    assert body["max_tokens"] == 128
    assert ids.count(SYSTEM) == (1 if mode == "none" else 2)
    assert ids.count(USER) == 1
    assert archive["tool/" + mode]["reasoning_effort"] == "low"


@pytest.mark.parametrize("invalid", ["extreme", True, 1.0, -0.1])
def test_bad_request_effort(archive, invalid):
    with pytest.raises(ValueError):
        render(archive["tool/auto"] | dict(reasoning_effort=invalid), Tokenizer())


def test_ignored_effort_changed_tools_and_stale_prompt(archive):
    tok = Tokenizer()
    body = archive["tool/named"]
    ids = render(body, tok)
    for wrong in (
        None,
        ids[:-1],
        render(archive["tool/auto"], tok),
        render(body | dict(reasoning_effort="none"), tok),
    ):
        with pytest.raises(ValueError, match="prompt IDs"):
            verify(body, tok, wrong)
    user = [USER, TEXT, *map(ord, "Thinking effort level: 0.2"), END]
    frame = [SYSTEM, *user[1:]]
    for wrong in (user, frame + frame + user, frame):
        with pytest.raises(ValueError):
            effective(wrong, tok)
