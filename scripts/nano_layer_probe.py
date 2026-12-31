"""One-layer counterfactuals for a fixed, public calibration prompt."""

from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.nano_full import require


def plan(sites):
    sites = tuple(sites)
    for i, kind, _ in layers():
        if kind == "M":
            for part in "qkv":
                yield "matrix", f"layers.{i}.attention.w{part}"
    for name in sites:
        if ".experts." in name:
            yield "estimate", name
    for name in sites:
        yield "operand", name


def rescue(raw, mx):
    import torch

    require(
        raw.shape == mx.shape and raw.dtype == mx.dtype == torch.bfloat16 and raw.ndim == 2, "Bad operand"
    )
    magnitude = raw.abs()
    threshold = magnitude.amax(-1, keepdim=True) * 0.875
    keep = (magnitude >= threshold) & (magnitude > 0)
    return torch.where(keep, raw, mx), keep


def local_metrics(kind, name, local, profile):
    """Read an isolated capture. Costs are diagnostic event milliseconds over prefill only."""
    from math import isfinite

    def checked(rows, n, width):
        require(
            len(rows) == n
            and all(len(row) == width and all(isfinite(x) and x >= 0 for x in row) for row in rows),
            "Invalid local evidence",
        )

    if kind == "operand":
        checked(local, 1, 6)
        _, _, kept, before, after, changed = local[0]
        require(before - after == changed <= kept, "Inconsistent outlier counts")

        def pair(phase):
            rows = profile[f"{phase}/{name}"]
            checked(rows, 4, 4)
            a, b, c, d = rows
            require(a[2:] == d[2:] == [0, 0] and b[2:] == c[2:], "Unstable local replay")
            return (a[1] + d[1]) / 2, (b[1] + c[1]) / 2, b[2]

        full, tail, decode = map(pair, (0, 4, 5))
        return 4 * full[0] + tail[0], 4 * full[1] + tail[1], int(full[2] + tail[2] + decode[2])
    if kind == "estimate":
        checked(local, 4, 8)
        require(
            all(row[4:6] == [0, 0] and row[2:4] == row[6:8] for row in local), "Ordered comparison failed"
        )
    else:
        require(kind == "matrix", "Unknown arithmetic change")
        checked(local, 5, 4)
    return sum(row[0] for row in local), sum(row[1] for row in local), int(sum(row[2] for row in local))
