import re
from collections import Counter

import pytest

from scripts import nano_register_placement as reg
from vllm_cdna2.io import digest


class Register:
    """Give each complete entry a distinct 14-token representation."""

    def __init__(self, fault=None):
        self.texts = []
        self.fault = fault

    def apply_chat_template(self, messages, *, add_generation_prompt):
        (message,) = messages
        assert message["role"] == "user" and add_generation_prompt
        text = message["content"]
        self.texts.append(text)
        ids = [1] + [10] * 26
        for unit, bay, code in re.findall(r"^Unit (\d+), bay (\d+) \| parcel code (\d{6})$", text, re.M):
            ids.extend(
                [int(unit), 100 + int(bay), *([11] * 9), 1000 + int(code[:3]), 1000 + int(code[3:]), 12]
            )
        ids.extend([13] * 31)
        if self.fault and len(self.texts) == 2:
            self.fault(ids)
        return ids


def test_only_two_whole_records_move():
    tokenizer = Register()
    cases = reg.fixtures(tokenizer)
    assert tuple(cases) == ("middle", "early")
    middle, early = (text.splitlines() for text in tokenizer.texts)
    assert Counter(middle) == Counter(early)
    assert [i for i, (x, y) in enumerate(zip(middle, early, strict=True)) if x != y] == [116, 579]
    assert middle[579] == early[116] == f"{reg.KEY} | parcel code {reg.ANSWER}"
    rows = [line.split(" | parcel code ") for line in middle[1:1158]]
    assert len({k for k, _ in rows}) == len({v for _, v in rows}) == 1157
    assert sum(k.startswith("Unit 708,") for k, _ in rows) > 1
    assert sum(k.endswith("bay 61") for k, _ in rows) > 1
    for case, offset in zip(cases.values(), (8130, 1648), strict=True):
        assert case["offset"] == offset and len(case["prompt"]) == 16256
        assert case["sha256"] == digest(case["prompt"])
        assert case["prompt"][offset : offset + 2] == [1638, 1492]


@pytest.mark.parametrize("position", [0, 3, 1636, 1637, 1648, 8119, 8132, 8133, -1])
def test_unexpected_changes_rejected(position):
    def corrupt(ids):
        ids[position] += 1

    with pytest.raises(ValueError):
        reg.fixtures(Register(corrupt))


def test_truncated_placement():
    with pytest.raises(ValueError):
        reg.fixtures(Register(lambda ids: ids.pop()))
