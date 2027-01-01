"""Layout C for the four independent slots of a short target graph."""

from functools import cache
from types import MappingProxyType

import torch

from vllm_cdna2.models.mistral5_nano import layout

GDP = ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")


@cache
def matrices():
    """Only unscaled BF16 weights. Exclude gates, packed projections and vocabulary."""
    names = []
    for layer, kind, routed in layout.layers():
        p = f"layers.{layer}."
        if kind == "M":
            names.extend(p + "attention." + suffix for suffix in (*GDP, "wo"))
        elif kind == "*":
            names.extend(p + "attention.indexer." + suffix for suffix in ("wk", "weights_proj"))
        if routed:
            names.extend(p + "routed_expert_" + side + "_proj" for side in ("down", "up"))
    schema = {key: value for key, value in layout.schema() if ".experts." not in key}
    result = {}
    for name in names:
        dtype, shape, _ = schema[name + ".weight"]
        if dtype != "BF16" or len(shape) != 2 or name + ".qscale_weight" in schema:
            raise ValueError("Unexpected four-slot projection format")
        result[name] = shape
    if len(result) != 296 or sum(n >= 128 for n, _ in result.values()) != 224:
        raise ValueError("Unexpected four-slot projection inventory")
    return MappingProxyType(result)


def launch(x, weight):
    """Reuse the original eight-lane reductions. Small grids keep four waves per tile."""
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv, ordered_mv_tiled

    n, k = weight.shape
    if not (
        x.shape == (4, k)
        and k in (768, 1536, 3072)
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    ):
        raise ValueError("Expected four BF16 rows and the original contiguous weight")
    out = torch.empty((4, n), dtype=torch.float32, device=x.device)
    args = (x.contiguous().view(torch.uint16), weight.view(torch.uint16), out, n)
    options = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    blocks = (n + 7) // 8
    if n >= 128:
        kernel = ordered_mv_tiled[(blocks, 1)](*args, 4, k, 4, **options)
    else:
        kernel = ordered_mv[(blocks, 4)](*args, k, **options)
    if kernel.n_spills:
        raise RuntimeError("Unexpected four-slot projection spill")
    return out


class _Row:
    """One view for a single GDP or expert call. Never mutate the shared bank."""

    def __init__(self, bank, row, inputs, last):
        self.bank = bank
        self.row = row
        self.inputs = inputs
        self.last = last

    def __getitem__(self, name):
        return self.bank[name]

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def linear(self, x, name):
        # The outer call performs the final projection once all four rows finish.
        if name == self.last and not self.inputs and x.shape == (1, matrices()[name][1]):
            self.last = None
            return x
        if x is not self.row or name not in self.inputs:
            raise ValueError("Unexpected four-slot projection input")
        return self.inputs.pop(name)


class FourReads:
    """One inventory per warm-up or capture. Nothing retained across steps."""

    def __init__(self, bank):
        self.bank = bank
        self.pending = dict(matrices())

    def project(self, x, name):
        weight = self.bank[name + ".weight"]
        if self.pending.pop(name, None) != weight.shape:
            raise ValueError("Unexpected or duplicate four-slot projection")
        return launch(x, weight).to(torch.bfloat16)

    def finish(self):
        if self.pending:
            raise RuntimeError("Incomplete four-slot projection inventory")

    def _rows(self, x, names, last):
        if x.shape != (4, 3072):
            raise ValueError("Expected four independent hidden rows")
        inputs = {name: self.project(x, name).split(1) for name in names}
        for i, row in enumerate(x.split(1)):
            view = _Row(self.bank, row, {name: parts[i] for name, parts in inputs.items()}, last)
            yield view, row
            if view.last is not None:
                raise RuntimeError("Missing four-slot output projection")

    def recurrent(self, prefix, x, pool, indices):
        from vllm_cdna2.models.mistral5_nano.ordered_graph import recurrent_one

        a = prefix + "attention."
        last = a + "wo"
        rows = self._rows(x, [a + name for name in GDP], last)
        parts = [
            recurrent_one(view, prefix, row, pool, slot)
            for (view, row), slot in zip(rows, indices.split(1), strict=True)
        ]
        return self.project(torch.cat(parts), last)

    def routed(self, prefix, shortcut, reduce):
        from vllm_cdna2.models.mistral5_nano.model import routed

        last = prefix + "routed_expert_up_proj"
        rows = self._rows(shortcut, [prefix + "routed_expert_down_proj"], last)
        parts, ids = zip(*(routed(view, prefix, row, reduce) for view, row in rows), strict=True)
        return self.project(torch.cat(parts), last), torch.cat(ids)
