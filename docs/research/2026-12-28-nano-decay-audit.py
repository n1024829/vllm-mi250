"""Reproduce the paired Nano CPU trajectories of 12624 in the pinned offline image."""

import argparse
from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
from threading import local
from unittest.mock import patch

import torch

from vllm_cdna2.io import save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5_nano import history_audit, layout, mtp_replay, quality
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.ordered_experiment import _reference_softplus_tail


def replay(model, kit, root):
    require(not torch.cuda.is_available(), "Use an isolated CPU allocation")
    root.mkdir()
    context = local()
    block, route, decay = target.block, cpu.route, cpu.decay_logits
    traces = {}
    indices = list(layout.layers())

    def observe(field, value, margin=None):
        key = (context.layer, field)
        pos = context.pos
        require(torch.isfinite(value).all(), "Nonfinite paired state")
        if not context.changed:
            require(key not in context.snapshot, "Duplicate layer observation")
            context.snapshot[key] = (value.clone(), margin)
            return
        base, m = context.snapshot.pop(key)
        require(base.shape == value.shape, "Different shapes")
        trace = context.trace
        trace["observations"][field] += 1
        if not torch.equal(base, value):
            trace["differences"][field] += 1
            if field not in trace["first"]:
                trace["first"][field] = dict(
                    position=pos,
                    layer=context.layer,
                    original_margin=m,
                    trial_margin=margin,
                    maximum=float((base.double() - value.double()).abs().max()),
                )

    def trace_decay(a, x, bias, limit):
        y = decay(a, x, bias, limit)
        if context.changed:
            v = x.float() + bias.float()
            require(v.shape == (24,), "Unexpected head count")
            corrected = -a.float().exp()[16:] * _reference_softplus_tail(v[16:])
            y[16:] = corrected if limit is None else corrected.clamp_min(limit)
        observe("decay", y.exp())
        return y

    def trace_route(logits, bias, moe, padding=None):
        require(moe["router_bias_space"] == "score" and padding is None, "Invalid route layout")
        gains, ids = route(logits, bias, moe, padding)
        scores = logits.float().sigmoid() + bias.float()
        gap = float(quality.route_check(scores, ids).item())
        observe("scores", scores)
        observe("routes", ids, gap)
        observe("gains", gains)
        return gains, ids

    def traced_block(streams, t, cfg, kind, moe, state, selected=None):
        i, k, m = indices[context.index]
        require((kind, moe) == (k, m), "Unexpected layer order")
        context.layer = i
        result, out = block(streams, t, cfg, kind, moe, state, selected)
        if kind == "M":
            observe("conv", out.conv)
            observe("memory", out.memory)
        observe("residual", result)
        context.index += 1
        return result, out

    class Paired(target.TextTarget):
        def step(self, token):
            if not hasattr(self, "shadow"):
                # Reuse immutable weights. Each trajectory owns its mutable layer state.
                self.shadow = copy(self)
                self.shadow.layers = [[i, k, m, t, deepcopy(state)] for i, k, m, t, state in self.layers]
                self.trace = dict(inputs=[], observations=Counter(), differences=Counter(), first={})
                traces[self] = self.trace
            context.trace = self.trace
            self.trace["inputs"].append(token)
            context.pos = len(self.trace["inputs"])
            context.snapshot = {}
            context.index = 0
            context.changed = False
            # Bypass the outer capture subclass when stepping the unmodified shadow.
            orig = super(Paired, self.shadow).step(token)
            observe("readout", orig)
            require(context.index == len(indices), "Incomplete baseline")
            context.index = 0
            context.changed = True
            result = super().step(token)
            observe("readout", result)
            require(context.index == len(indices) and not context.snapshot, "Incomplete paired observations")
            return result

    try:
        with (
            patch.object(target, "TextTarget", Paired),
            patch.object(target, "block", traced_block),
            patch.object(cpu, "route", trace_route),
            patch.object(cpu, "decay_logits", trace_decay),
        ):
            mtp_replay.capture(model, kit, root / "capture")
    finally:
        for trace in traces.values():
            inputs = trace.pop("inputs")
            names = [n for n, (_, p) in CASES.items() if inputs[: len(p)] == p]
            if len(names) == 1:
                print("DIFF", names[0], len(inputs), trace, flush=True)
                save(root / (names[0] + "-diff.json"), trace)
    require(len(traces) == len(CASES), "Incomplete trajectory set")
    require(sha(root / "capture/reference.json") == mtp_replay.EXTENDED, "CPU reference changed")
    print("hidden", sha(root / "capture/hidden.safetensors"), flush=True)
    torch.set_num_threads(4)
    print("FP64", history_audit.readout(model, kit, root / "capture", root / "audit.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "kit", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    replay(args.model, args.kit, args.output)
