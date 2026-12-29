"""Fresh parcel histories for the one-request Nano 16K study (#214)."""

from vllm_cdna2.io import digest

LIMIT = 16_384
CAP = 128
LENGTH = LIMIT - CAP
TARGET = "Unit 526, bay 38"
CASES = (
    ("early", 10, "629374"),
    ("middle", 50, "285163"),
    ("late", 90, "741092"),
    ("swap", 50, "394827"),
)


def _records():
    """Cover 20 units and 100 bays without reusing a key, code or target answer."""
    reserved = {code for _, _, code in CASES}
    records = []
    for i in range(2000):
        unit, bay = divmod((137 * i + 13) % 2000, 100)
        key = f"Unit {520 + unit}, bay {bay:02}"
        code = str(100000 + int(digest(["nano-register-16k", i]), 16) % 900000)
        if key != TARGET and code not in reserved:
            records.append(f"{key} | parcel code {code}\n")
            reserved.add(code)
    return records


def fixtures(tokenizer):
    """Fit whole records and verify the location of a local change after tokenization."""
    records = _records()
    middle, swapped = CASES[1][2], CASES[3][2]

    def encode(count, padding=1, depth=50, answer=middle):
        offset = count * depth // 100
        text = (
            "Parcel register. Each unit and bay pair has exactly one entry.\n"
            + "".join(records[:offset])
            + f"{TARGET} | parcel code {answer}\n"
            + "".join(records[offset:count])
            + "End of register.\nPage mark "
            + "0" * padding
            + f"\nWhat is the parcel code for {TARGET}? Reply with only the six digits."
        )
        if text.count(TARGET) != 2 or text.count(answer) != 1:
            raise ValueError("Ambiguous parcel register")
        return tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)

    # Fit the middle case first. Include the publisher chat template in both
    # searches because the padding may contain several digits per token.
    low, high = 100, len(records)
    while low < high:
        n = (low + high + 1) // 2
        if len(encode(n)) <= LENGTH:
            low = n
        else:
            high = n - 1
    count = low
    left, right = 1, 192
    while left < right:
        n = (left + right) // 2
        if len(encode(count, n)) < LENGTH:
            left = n + 1
        else:
            right = n

    result = {}
    for name, depth, answer in CASES:
        prompt = encode(count, left, depth, answer)
        if (
            len(prompt) != LENGTH
            or type(prompt[0]) is not int
            or prompt[0] != 1
            or any(type(t) is not int or not 2 < t < 262144 for t in prompt[1:])
        ):
            raise ValueError("Invalid 16K chat prompt")
        other = encode(count, left, depth, swapped if answer == middle else middle)
        changed = [i for i, (a, b) in enumerate(zip(prompt, other, strict=True)) if a != b]
        if not changed or changed[-1] - changed[0] > 5 or abs(changed[0] / LENGTH - depth / 100) > 0.02:
            raise ValueError("Wrong 16K answer location")
        result[name] = dict(prompt=prompt, answer=answer, sha256=digest(prompt), offset=changed[0])
    if len({case["sha256"] for case in result.values()}) != len(CASES):
        raise ValueError("Duplicate 16K prompt")
    return result
