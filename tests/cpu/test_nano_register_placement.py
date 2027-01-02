import re
from collections import Counter

import pytest

from scripts import nano_register_conflicts as conflicts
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


def test_conflicts_keep_bays_and_requested_entry_fixed():
    tokenizer = Register()
    cases = conflicts.fixtures(tokenizer)
    assert tuple(cases) == (
        "727_before",
        "727_after",
        "748_after",
        "748_before",
        "762_before",
        "762_after",
        "791_after",
        "791_before",
    )
    keys, values = set(), set()
    for i, (unit, bay, answer, *_) in enumerate(conflicts.CASES):
        before, after = [text.splitlines() for text in tokenizer.texts[2 * i : 2 * i + 2]]
        assert Counter(before) == Counter(after)
        assert before[0] == after[0] and before[1158:] == after[1158:]
        a, b = before[1:1158], after[1:1158]
        assert [j for j in range(1157) if a[j] != b[j]] == [20, 49, 220, 249]
        assert (a[20], a[49]) == (b[220], b[249])
        assert all(
            x.split(" |")[0].split(",")[1] == y.split(" |")[0].split(",")[1]
            for x, y in zip(a, b, strict=True)
        )
        assert a[115] == b[115] == f"Unit {unit}, bay {bay:02} | parcel code {answer}"
        for arm, lines, positions in (("before", a, [20, 49]), ("after", b, [])):
            assert [j for j, line in enumerate(lines[:115]) if line.startswith(f"Unit {unit},")] == positions
            case = cases[f"{unit}_{arm}"]
            assert case["offset"] == 1648 and case["answer"] == answer
            assert case["sha256"] == digest(case["prompt"])
            assert case["prompt"][1648:1650] == [1000 + int(answer[:3]), 1000 + int(answer[3:])]
        for line in a:
            key, code = line.split(" | parcel code ")
            assert key not in keys and code not in values
            keys.add(key)
            values.add(code)
        assert sum(f"bay {bay:02} " in line for line in a) > 1
    assert len(keys) == len(values) == 4628


@pytest.mark.parametrize("position", [0, 27, 307, 713, 1648, 3107, 3513, -1])
def test_conflict_pair_rejects_changed_tokens(position):
    def corrupt(ids):
        ids[position] += 1

    with pytest.raises(ValueError):
        conflicts.fixtures(Register(corrupt))


def test_conflicts_reject_duplicate_and_truncated_prompts():
    with pytest.raises(ValueError):
        conflicts.fixtures(Register(lambda ids: ids.pop()))

    class Duplicate(Register):
        def apply_chat_template(self, *args, **kwargs):
            return [1] + [10] * 16255

    with pytest.raises(ValueError, match="Duplicate"):
        conflicts.fixtures(Duplicate())


def _trace(tokens):
    return dict(
        tokens=tokens,
        scores=[-0.1] * len(tokens),
        top_two=[[(t, -0.1), (2000, -0.4)] for t in tokens],
        finish="stop" if tokens[-1] == 2 else "length",
    )


def test_diagnostic_keeps_unknown_code_and_runner_up_positions():
    row = _trace([34, 1000, 1001, 35, 1002, 2])
    row["top_two"][1][1] = (35, -0.4)
    row["top_two"][4][1] = (2, -0.4)
    pieces = {1000: b"000007 912", 1001: b"674", 1002: b"912674"}
    assert conflicts.diagnose(row, "912674", pieces.__getitem__) == dict(
        first_code="000007",
        requested_count=2,
        close_ranks=[None, 2, None, 1, None, None],
        eos_ranks=[None, None, None, None, 2, 1],
    )


def test_diagnostic_respects_special_boundaries_and_whole_ascii_runs():
    row = _trace([34, 1000, 35, 1001, 2])
    pieces = {1000: b"9126740 912", 1001: b"674 0912674 " + "９１２６７４".encode()}
    result = conflicts.diagnose(row, "912674", pieces.__getitem__)
    assert result["first_code"] is None and result["requested_count"] == 0


def test_capped_copy_with_incomplete_utf8_and_no_closing_evidence():
    row = _trace([34] + [1000] * 510 + [1001])
    pieces = {1000: b" ", 1001: b"912674\xe2"}
    result = conflicts.diagnose(row, "912674", pieces.__getitem__)
    assert result["first_code"] == "912674" and result["requested_count"] == 1
    assert result["close_ranks"] == result["eos_ranks"] == [None] * 512


def test_diagnostic_rejects_bad_answer_or_trace_before_decoding():
    row = _trace([1000, 2])
    with pytest.raises(ValueError, match="requested code"):
        conflicts.diagnose(row, "91267", None)
    row["top_two"].pop()
    with pytest.raises(ValueError, match="Incomplete decision"):
        conflicts.diagnose(row, "912674", None)
