"""A fixed-length placement comparison for the locked Nano tokenizer (#310)."""

from scripts.nano_register_pairs import CAP, LENGTH, _records
from scripts.nano_retrieval import _prompt, _record
from vllm_cdna2.io import digest

ORDER = ("middle", "early")
KEY = "Unit 708, bay 61"
ANSWER = "638492"
COUNT = 1157
# Token offsets in the locked chat template, before the unit and before its code.
FIRST, WIDTH, CODE = 27, 14, 11


def fixtures(tokenizer):
    """Exchange complete entries. Preserve the query, padding and all other tokens."""
    middle, early = COUNT // 2, COUNT // 10
    records = _records(700, KEY, {ANSWER})[: COUNT - 1]
    records.insert(middle, _record(KEY, ANSWER))
    if len(records) != COUNT or CAP != 512:
        raise ValueError("Unexpected register size or generation cap")
    cases = {}
    for name, pos in zip(ORDER, (middle, early), strict=True):
        text = (
            "Parcel register. Each unit and bay pair has exactly one entry.\n"
            + "".join(records)
            + "End of register.\nPage mark 0\n"
            + f"What is the parcel code for {KEY}? Reply with only the six digits."
        )
        if text.count(KEY) != 2 or text.count(ANSWER) != 1:
            raise ValueError("Ambiguous parcel register")
        ids = _prompt(tokenizer, text)
        if (
            len(ids) != LENGTH
            or type(ids[0]) is not int
            or ids[0] != 1
            or any(type(t) is not int or not 2 < t < 262144 for t in ids[1:])
        ):
            raise ValueError("Invalid placement tokens")
        cases[name] = dict(prompt=ids, answer=ANSWER, sha256=digest(ids), offset=FIRST + pos * WIDTH + CODE)
        records[early], records[middle] = records[middle], records[early]

    expected = list(cases["middle"]["prompt"])
    a, b = (FIRST + pos * WIDTH for pos in (early, middle))
    if expected[a + CODE : a + CODE + 2] == expected[b + CODE : b + CODE + 2]:
        raise ValueError("Expected distinct parcel codes")
    expected[a : a + WIDTH], expected[b : b + WIDTH] = expected[b : b + WIDTH], expected[a : a + WIDTH]
    if expected != cases["early"]["prompt"]:
        raise ValueError("Unexpected token change outside the record exchange")
    return cases
