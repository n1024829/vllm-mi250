"""Six prospective 16K Nano retrieval prompts. No generation or scoring here."""

from bisect import bisect_left, bisect_right

from scripts.nano_retrieval import _prompt, _record
from vllm_cdna2.io import digest

LENGTH = 16_256
CAP = 512
PAIRS = (
    ("early", 10, "Unit 627, bay 48", "621945", "358276"),
    ("middle", 50, "Unit 642, bay 16", "735648", "862719"),
    ("late", 90, "Unit 675, bay 82", "483912", "159367"),
)
ORDER = ("early", "middle", "late", "late_swap", "middle_swap", "early_swap")
REPEAT = ("middle_swap", "middle")


def _records(base, target, reserved):
    """Use disjoint unit ranges. Each key occurs at most once in a register."""
    records = []
    for i in range(2000):
        unit, bay = divmod((137 * i + 13) % 2000, 100)
        key = f"Unit {base + unit}, bay {bay:02}"
        code = str(100000 + int(digest(["nano-pairs-16k", base, i]), 16) % 900000)
        if key != target and code not in reserved:
            records.append(_record(key, code))
            reserved.add(code)
    return records


def _pair(tokenizer, records, target, depth, first, second):
    def encode(count, padding=1, answer=first):
        index = count * depth // 100
        text = (
            "Parcel register. Each unit and bay pair has exactly one entry.\n"
            + "".join(records[:index])
            + _record(target, answer)
            + "".join(records[index:count])
            + "End of register.\nPage mark "
            + "0" * padding
            + f"\nWhat is the parcel code for {target}? Reply with only the six digits."
        )
        if text.count(target) != 2 or text.count(answer) != 1:
            raise ValueError("Ambiguous parcel register")
        return _prompt(tokenizer, text)

    # Fit whole records with the locked chat template, then adjust the page mark.
    count = bisect_right(range(len(records) + 1), LENGTH, lo=100, key=lambda n: len(encode(n))) - 1
    padding = bisect_left(range(193), LENGTH, lo=1, key=lambda n: len(encode(count, n)))
    if count < 100 or padding > 192:
        raise ValueError("Cannot fit the 16K register")
    prompts = [encode(count, padding, answer) for answer in (first, second)]
    for p in prompts:
        if (
            len(p) != LENGTH
            or type(p[0]) is not int
            or p[0] != 1
            or any(type(t) is not int or not 2 < t < 262144 for t in p[1:])
        ):
            raise ValueError("Invalid 16K chat prompt")
    changed = [i for i, (a, b) in enumerate(zip(*prompts, strict=True)) if a != b]
    if (
        not changed
        or changed[-1] - changed[0] > 5
        or any(abs(i / LENGTH - depth / 100) > 0.02 for i in changed)
    ):
        raise ValueError("Expected one localized answer swap")
    return [
        dict(prompt=p, sha256=digest(p), answer=answer, offset=changed[0])
        for p, answer in zip(prompts, (first, second), strict=True)
    ]


def fixtures(tokenizer):
    """Commit to all three depth pairs together, in the declared launch order."""
    reserved = {code for *_, a, b in PAIRS for code in (a, b)}
    if len(reserved) != 6:
        raise ValueError("Repeated answer")
    cases = {}
    for i, (name, depth, key, a, b) in enumerate(PAIRS):
        records = _records(620 + 20 * i, key, reserved)
        cases[name], cases[name + "_swap"] = _pair(tokenizer, records, key, depth, a, b)
    if len({c["sha256"] for c in cases.values()}) != 6:
        raise ValueError("Duplicate 16K history")
    return {name: cases[name] for name in ORDER}
