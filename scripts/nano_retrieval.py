"""Frozen, untimed retrieval cases for the ordered Nano 8K worker."""

from vllm_cdna2.io import digest

VERSION = "nano-register-v1"
LIMIT = 8192
CAP = 128
LENGTH = LIMIT - CAP
CASES = (("early", 10, "756210"), ("middle", 50, "843725"), ("late", 90, "318069"), ("swap", 50, "975342"))
KEY = "Unit 427, bay 55"
VISIBLE_VERSION = "nano-register-v2"
VISIBLE_KEY = "Unit 423, bay 68"
VISIBLE_CASES = (
    ("early", 10, "650273"),
    ("middle", 50, "386045"),
    ("late", 90, "517384"),
    ("swap", 50, "902516"),
)


def _record(key, code):
    return f"{key} | parcel code {code}\n"


def _register(count, depth, answer, padding, *, version=VERSION, target=KEY):
    """Match one key in a register with many same-unit and same-bay decoys."""
    lines = []
    for i in range(count):
        # Visit each unit and bay pair at most once. The permutation
        # keeps similar keys distributed across the register.
        unit, bay = divmod((i * 137 + 13) % 1000, 100)
        key = f"Unit {420 + unit}, bay {bay:02}"
        if key != target:
            code = 100000 + int(digest([version, i]), 16) % 900000
            lines.append(_record(key, code))
    lines.insert(len(lines) * depth // 100, _record(target, answer))
    text = (
        "Parcel register. Each unit and bay pair has exactly one entry.\n"
        + "".join(lines)
        + "End of register.\n"
        + "Page mark "
        + "0" * padding
        + "\n"
        + f"What is the parcel code for {target}? Reply with only the six digits."
    )
    if text.count(target) != 2 or text.count(answer) != 1 or len(lines) < 100:
        raise ValueError("Ambiguous or incomplete parcel register")
    return text


def _prompt(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)


def fixtures(tokenizer, *, version=VERSION):
    """Fit whole records inside a single user message. Never truncate chat tokens."""

    if version == VERSION:
        target, spec = KEY, CASES
    elif version == VISIBLE_VERSION:
        target, spec = VISIBLE_KEY, VISIBLE_CASES
    else:
        raise ValueError("Unknown 8K register")
    middle_code, swap_code = spec[1][2], spec[3][2]

    def encode(count, depth=50, answer=middle_code, padding=1):
        return _prompt(tokenizer, _register(count, depth, answer, padding, version=version, target=target))

    low, high = 100, 999
    while low < high:
        n = (low + high + 1) // 2
        if len(encode(n)) <= LENGTH:
            low = n
        else:
            high = n - 1
    # The locked Tekken vocabulary can encode three zeroes in one token.
    # Measure the complete chat template, including both padding boundaries.
    left, right = 1, 192
    while left < right:
        middle = (left + right) // 2
        if len(encode(low, padding=middle)) < LENGTH:
            left = middle + 1
        else:
            right = middle
    padding = left
    if len(encode(low, padding=padding)) != LENGTH:
        raise ValueError("Unexpected register padding")
    cases = {}
    for name, depth, answer in spec:
        prompt = encode(low, depth, answer, padding)
        if (
            len(prompt) != LENGTH
            or prompt[0] != 1
            or 1 in prompt[1:]
            or 2 in prompt
            or any(type(t) is not int or not 0 <= t < 262144 for t in prompt)
        ):
            raise ValueError("Invalid 8K chat prompt")
        # A local edit must affect just the answer digits at the intended depth.
        other = swap_code if name != "swap" else middle_code
        alternate = encode(low, depth, other, padding)
        diff = [i for i, (a, b) in enumerate(zip(prompt, alternate, strict=True)) if a != b]
        if not diff or diff[-1] - diff[0] > 5 or abs(diff[0] / LENGTH - depth / 100) > 0.02:
            raise ValueError("Wrong target location")
        cases[name] = dict(prompt=prompt, answer=answer, offset=diff[0], sha256=digest(prompt))
    if len({case["sha256"] for case in cases.values()}) != len(spec):
        raise ValueError("Duplicate prompt")
    return cases


def correct(tokenizer, row, answer):
    """Require the full answer and a natural EOS, with no trailing alternative."""
    ids = row["tokens"]
    return (
        row["finish"] == "stop"
        and 1 < len(ids) <= CAP
        and type(ids[-1]) is int
        and ids[-1] == 2
        and all(type(t) is int and 2 < t < 262144 for t in ids[:-1])
        and tokenizer.decode(ids[:-1], skip_special_tokens=False).strip() == answer
    )


def visible_correct(tokenizer, row, answer):
    """Grade a complete v2 response. Always keep the independent v1 raw grade."""
    ids = row["tokens"]
    if (
        row["finish"] != "stop"
        or not 5 <= len(ids) <= CAP
        or any(type(t) is not int for t in ids)
        or ids[0] != 34
        or ids[-1] != 2
        or ids.count(35) != 1
        or len(answer) != 6
        or not answer.isascii()
        or not answer.isdecimal()
    ):
        return False
    end = ids.index(35)
    if not 1 < end < len(ids) - 2:
        return False
    # Tekken v15 reserves the first 1,000 IDs. Only the two delimiters
    # above and the final EOS are allowed in the complete response.
    if any(not 1000 <= t < 262144 for i, t in enumerate(ids[1:-1], 1) if i != end):
        return False
    return tokenizer.decode(ids[end + 1 : -1], skip_special_tokens=False).strip() == answer
