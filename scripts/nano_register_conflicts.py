"""Matched 16K Nano histories for the early same-unit distractor diagnostic."""

import re

from scripts.nano_continuation import _validate
from scripts.nano_register_pairs import CAP, LENGTH, _records
from scripts.nano_register_placement import CODE, COUNT, FIRST, WIDTH
from scripts.nano_retrieval import _prompt, _record
from vllm_cdna2.io import digest

# Disjoint twenty-unit ranges. Each row gives the target and two other bays.
CASES = (
    (727, 34, "912674", 56, 13),
    (748, 79, "564382", 28, 91),
    (762, 21, "371598", 87, 65),
    (791, 53, "826415", 42, 17),
)
TARGET = COUNT // 10
EXCHANGES = ((20, 220), (49, 249))
ORDER = tuple(
    f"{unit}_{arm}"
    for i, (unit, *_) in enumerate(CASES)
    for arm in (("after", "before") if i % 2 else ("before", "after"))
)


def _register(unit, bay, answer, first, second, reserved):
    key = f"Unit {unit}, bay {bay:02}"
    pool = {line.split(" |")[0]: line for line in _records(unit // 20 * 20, key, reserved)}
    fixed = {TARGET: _record(key, answer)}
    for (early, late), other in zip(EXCHANGES, (first, second), strict=True):
        # Exchange entire lines at equal bays so every bay stays at its original position.
        fixed[early] = pool.pop(f"Unit {unit}, bay {other:02}")
        fixed[late] = pool.pop(f"Unit {unit + 1}, bay {other:02}")
    # Skip other same-unit entries near or before the insertion point.
    fill = (line for i, line in enumerate(pool.values()) if i >= 130 or not line.startswith(f"Unit {unit},"))
    return key, [fixed[i] if i in fixed else next(fill) for i in range(COUNT)]


def _exchange(items, start, width):
    result = list(items)
    for early, late in EXCHANGES:
        a, b = start + width * early, start + width * late
        result[a : a + width], result[b : b + width] = result[b : b + width], result[a : a + width]
    return result


def fixtures(tokenizer):
    """Freeze all four pairs together. Only the two distractor pairs may move."""
    reserved = {answer for _, _, answer, *_ in CASES}
    if len(reserved) != len(CASES) or CAP != 512:
        raise ValueError("Invalid answer inventory or cap")
    cases = {}
    offset = FIRST + WIDTH * TARGET + CODE
    for case in CASES:
        unit, _, answer, *_ = case
        key, records = _register(*case, reserved)
        for arm, lines in (("before", records), ("after", _exchange(records, 0, 1))):
            text = (
                "Parcel register. Each unit and bay pair has exactly one entry.\n"
                + "".join(lines)
                + "End of register.\nPage mark 0\n"
                + f"What is the parcel code for {key}? Reply with only the six digits."
            )
            if text.count(key) != 2 or text.count(answer) != 1:
                raise ValueError("Ambiguous parcel register")
            ids = _prompt(tokenizer, text)
            if (
                len(ids) != LENGTH
                or type(ids[0]) is not int
                or ids[0] != 1
                or any(type(t) is not int or not 2 < t < 262144 for t in ids[1:])
            ):
                raise ValueError("Invalid conflict prompt")
            if arm == "after" and ids != _exchange(cases[f"{unit}_before"]["prompt"], FIRST, WIDTH):
                raise ValueError("Unexpected change outside the distractor exchanges")
            cases[f"{unit}_{arm}"] = dict(prompt=ids, sha256=digest(ids), answer=answer, offset=offset)
    if len({item["sha256"] for item in cases.values()}) != len(ORDER):
        raise ValueError("Duplicate conflict history")
    return {name: cases[name] for name in ORDER}


def diagnose(row, answer, token_bytes):
    """Describe copying and closure, independently of the raw and visible grades."""
    _validate(row, CAP)
    if not re.fullmatch("[0-9]{6}", answer):
        raise ValueError("Invalid requested code")
    # Match across token boundaries, even if a capped output ends mid-character.
    output = b"".join(token_bytes(t) if t >= 1000 else b"|" for t in row["tokens"])
    codes = re.findall(rb"(?<![0-9])[0-9]{6}(?![0-9])", output)

    def ranks(token):
        return [
            next((rank for rank, (t, _) in enumerate(pair, 1) if t == token), None) for pair in row["top_two"]
        ]

    return dict(
        first_code=codes[0].decode("ascii") if codes else None,
        requested_count=codes.count(answer.encode("ascii")),
        close_ranks=ranks(35),
        eos_ranks=ranks(2),
    )
