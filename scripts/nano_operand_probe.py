"""Read-only controls from the Nano direct-operand calibration."""

from vllm_cdna2.models.mistral5_nano import quality
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.nano_full import require


def sites():
    for i, kind, moe in layers():
        if kind == "*":
            for key in ("wq", "wk", "wv", "wo", "indexer.wq_b"):
                yield f"layers.{i}.attention.{key}"
        if moe or kind == "-":
            for key in ("shared_experts", "experts") if moe else ("ffn.ffn",):
                for part in (1, 2):
                    yield f"layers.{i}.{key}.w{part}"


def family(name):
    return name.split(".", 2)[2]


def prompt(tokenizer, tag, tail):
    text = "".join(
        f"Batch {tag}-{tail}-{i}. Place {i * 7 % 113} brass pins in tray {i % 13}. Record the balance.\n"
        for i in range(220)
    )
    ids = list(tokenizer.encode(text))[: 2048 + tail + 2]
    require(len(ids) == 2050 + tail, "Short calibration input")
    return ids


def delta(a, b):
    import torch

    require(a.shape == b.shape and a.dtype == b.dtype and a.is_floating_point(), "Unmatched observations")
    return torch.stack(
        (
            (
                a.contiguous().view(torch.uint8).reshape(a.numel(), -1)
                != b.contiguous().view(torch.uint8).reshape(b.numel(), -1)
            )
            .any(1)
            .sum()
            .double(),
            (a - b).abs().max().double(),
        )
    )


def check_rows(rows):
    import math

    require(all(math.isfinite(x) for row in rows for x in row), "Nonfinite observation")


def routes(a, b):
    import torch

    (ids, gains, gap), (other, alt, second) = a, b
    require(
        ids.shape == other.shape == gains.shape == alt.shape == (len(gap), 10) and gap.shape == second.shape,
        "Incomplete routes",
    )
    changed = (ids != other).any(1)
    membership = (ids.sort(1).values != other.sort(1).values).any(1)
    first = changed.int().argmax()
    return torch.stack(
        (
            membership.sum(),
            (changed & ~membership).sum(),
            (gains != alt).any(1).sum(),
            gap.min(),
            second.min(),
            first,
            gap[first],
            second[first],
        )
    ).double()


def compare(ref, alt, ids, *, rollback=False):
    import torch

    require(len(ids) in (2434, 2554), "Unexpected calibration length")
    require(list(ref["logits"]) == list(alt["logits"]) == list(range(6)), "Incomplete teacher rows")
    result = {}
    for key in ("routes", "mixed", "states", "logits"):
        a, b = ref[key], alt[key]
        require(a.keys() == b.keys(), "Missing checkpoint")
        values = torch.stack([(routes if key == "routes" else delta)(v, b[k]) for k, v in a.items()]).tolist()
        check_rows(values)
        if rollback:
            require(not any(any(row[: 3 if key == "routes" else 1]) for row in values), "Rollback mismatch")
        result[key] = {k: row for k, row in zip(a, values) if any(row[: 3 if key == "routes" else 1])}
    result["teacher"] = quality.distributions(
        *(torch.cat(list(t["logits"].values())) for t in (ref, alt)),
        [ids[512 * i] for i in range(1, 5)] + ids[-2:],
    )
    return result
