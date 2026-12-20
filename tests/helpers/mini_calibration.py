import math

import torch

from tests.helpers.dspark_pair import require
from vllm_cdna2 import oracle
from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.io import canonical
from vllm_cdna2.kernels.common.reference import numerics, reference
from vllm_cdna2.models.inkling2_mini.dflash_cpu import CPUProjection


def scalar_projection(tensors, name, expert, column, activation, outer, fmt):
    """Decode one complete output row, independently of the vectorised lookup tables."""
    weights = reference.decode(
        tensors[name][expert, column].tolist(),
        tensors[name + "_scale"][expert, column].tolist(),
        n=1,
        k=len(activation),
        fmt=fmt,
    )[0]
    if fmt == "nvfp4":
        outer *= float(tensors[name + "_amax"][expert]) / float(tensors[name + "_outer_scale_denominator"])
    return math.fsum(a * b for a, b in zip(activation, weights, strict=True)) * outer


class Audit(CPUProjection):
    """Sample every route of the last prompt token on each physical visit."""

    def __init__(self):
        super().__init__()
        self.schedule = numerics.visits(models()[MINI]["config"]["text_config"])
        self.samples = None

    def router(self, module, args, result):
        if self.samples is None:
            return
        index = len(self.samples)
        layer, loop = self.schedule[index]
        require(module is self.layers[layer].mlp.gate, "Unexpected router order")
        x = args[0][-1].double()
        scores = torch.mv(module.weight.double(), x).sigmoid()
        ids = result[2][-1]
        weights = scores[ids]
        weights = weights / weights.sum() * 8
        chosen = (scores + module.e_score_correction_bias.double()).topk(8).indices
        self.samples.append(
            dict(
                visit=index,
                layer=layer,
                loop=loop,
                routes_match=set(chosen.tolist()) == set(ids.tolist()),
                weight_gap=float((result[1][-1].double() - weights).abs().max()),
            )
        )
        self.row = -len(ids)
        self.routing = result[1][-1].double().tolist()
        self.activations = [x.tolist()] * len(ids)
        self.ids = ids.tolist()

    def __call__(self, tensors, name, ids, values, maximum, repetitions):
        result = super().__call__(tensors, name, ids, values, maximum, repetitions)
        if self.samples is None:
            return result
        if ids[self.row :].tolist() != self.ids:
            raise ValueError("Routed projection order changed")
        samples = []
        for j, expected in enumerate(self.activations):
            row = self.row + j
            samples.append(
                self.sample(tensors, name, ids, values, maximum, repetitions, result, row, expected)
            )
            if name == "w13_weight":
                # Reconstruct the individual routed down-projection inputs.
                gate, up = result[row].double().reshape(-1, 2).T
                routed = 4 * (gate / 4).tanh() * gate.sigmoid() * 25 * (up / 25).tanh() * self.routing[j]
                self.activations[j] = routed.tolist()
        self.samples[-1][name] = samples
        return result

    @staticmethod
    def sample(tensors, name, ids, values, maximum, repetitions, result, row, expected):
        fmt = "nvfp4" if maximum is not None else "mxfp8"
        quant, outer = numerics.activation(expected, fmt)
        observed = values[row].float().tolist()
        if fmt == "nvfp4":
            # W13 repeats each token maximum for all routes. W2 has one per routed row.
            require(
                float(maximum[row // repetitions]) == max(abs(numerics.bf16(v)) for v in expected),
                "Wrong activation maximum",
            )
        expert = int(ids[row])
        columns = [0, 1, result.shape[1] // 2, result.shape[1] - 1]
        exact = [scalar_projection(tensors, name, expert, j, observed, outer, fmt) for j in columns]
        output = result[row, columns].float().tolist()
        require(all(math.isfinite(v) for v in exact + output), "Nonfinite projection")
        return dict(
            fmt=fmt,
            inputs=len(quant),
            outputs=result.shape[1],
            activation_mismatches=sum(a != b for a, b in zip(quant, observed, strict=True)),
            scalar_dots=len(columns),
            bf16_mismatches=sum(numerics.bf16(a) != b for a, b in zip(exact, output)),
            max_abs_before_rounding=max(abs(a - b) for a, b in zip(exact, output)),
            max_abs_after_rounding=max(abs(numerics.bf16(a) - b) for a, b in zip(exact, output)),
        )


def append_row(handle, case, position, prefix, logits):
    require(logits.shape == (oracle.vocab_size(),) and logits.isfinite().all(), "Wrong logits")
    handle.write(
        canonical(
            dict(
                id=case,
                position=position,
                prefix=prefix,
                logits=logits.tolist(),
                independent=False,
                diagnostic=True,
            )
        )
        + "\n"
    )
    best = logits.topk(2).values
    return float(best[0] - best[1])
