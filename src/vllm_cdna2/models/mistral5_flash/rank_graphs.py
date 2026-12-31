"""Diagnostic TP8 MTP feed-forward replay on frozen Flash target histories."""

import argparse
from dataclasses import dataclass
from functools import reduce
from operator import add
from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5_probe import sub
from vllm_cdna2.models.mistral5_flash.expert_graph import LATENT, RANKS, SLOTS, WIDTH, ExpertGraph

PREFIX = "mtp_layers.0."
DIM = 5632
SIZE = SLOTS * LATENT + DIM


class FeedForwardGraph(ExpertGraph):
    """Capture routed and shared projections together, retaining FP32 until reduction."""

    def __init__(self, weights, rank, *, prefix=PREFIX):
        shared = sub(weights, prefix + "shared_experts.")
        self.first = shared["w1.weight"].chunk(RANKS)[rank].contiguous().cuda()
        self.second = shared["w2.weight"].chunk(RANKS, 1)[rank].contiguous().cuda()
        self.shared = torch.zeros((1, DIM), device="cuda", dtype=cpu.BF)
        self.active = torch.empty((1, WIDTH), device="cuda", dtype=cpu.BF)
        self.common_table = fast.activation_table(routed=False).cuda()
        self.output = torch.empty(SIZE, device="cuda", dtype=torch.float32)
        super().__init__(weights, prefix, rank)

    def _run(self):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        super()._run()
        up = (self.shared.float() @ self.first.float().T).bfloat16()
        launch.prepare(up, self.common_table, self.active, activate=True, mx=False)
        self.output[:-DIM].copy_(self.w2.flatten())
        self.output[-DIM:].copy_((self.active.float() @ self.second.float().T).flatten())

    def apply(self, x, ids, shared):
        self.x.copy_(x)
        self.ids.copy_(ids)
        self.shared.copy_(shared)
        self.output.fill_(float("nan"))
        self.replay()
        return self.output.cpu()


def reductions(parts):
    if len(parts) != RANKS or any(p.dtype != torch.float32 or p.shape != (SIZE,) for p in parts):
        raise ValueError("Expected eight complete FP32 partials")
    tree = parts
    while len(tree) > 1:
        tree = [a + b for a, b in zip(tree[::2], tree[1::2], strict=True)]
    return dict(serial=reduce(add, parts), balanced=tree[0])


def drift(actual, expected):
    delta = (actual.float() - expected.float()).norm(dim=-1)
    ratio = delta / expected.float().norm(dim=-1).clamp_min(1e-30)
    if not torch.isfinite(ratio).all():
        raise ValueError("Nonfinite projection")
    return dict(max_relative_l2=ratio.max().item(), changed=(actual != expected).sum().item())


@dataclass
class Case:
    history: str
    position: int
    step: tuple
    inputs: tuple
    slots: torch.Tensor
    common: torch.Tensor
    scores: torch.Tensor
    hidden: torch.Tensor
    routes: torch.Tensor


def cases(folder, expected, weights, cfg, lock):
    path = folder / "manifest.json"
    tensor = folder / "history.safetensors"
    trace = read(path)
    if (
        sha(path) != expected
        or sha(tensor) != trace["hidden_sha256"]
        or trace["revision"] != lock["revision"]
        or trace["draft"] != digest(lock)
    ):
        raise ValueError("Unverified target history")
    rows = load_file(str(tensor))["hidden"]
    if rows.shape != (len(trace["tokens"]) - 1, DIM) or rows.dtype != cpu.BF or len(rows) < 2:
        raise ValueError("Incomplete target history")
    t = sub(weights, PREFIX)
    limit = cfg["squared_relu_tanh_clamp_scale"]
    if limit != 16.0:
        raise ValueError("Unexpected activation clamp")
    cache = None
    for pos, token in enumerate(trace["tokens"][1:]):
        step = draft.prepare(token, rows[pos : pos + 1], cache, weights, cfg)
        cache, _, shared, shortcut, _, ids = step
        x = cpu.linear(shortcut, t, "routed_expert_down_proj")
        experts = ids[0].tolist()
        pairs = [cpu.bank(t, experts, p) for p in (1, 2)]
        slots = cpu.expert_slots(x, ids, experts, *pairs, limit)
        up = cpu.linear(shared, t, "shared_experts.w1")
        common = cpu.linear(cpu.activate(up, limit, routed=False), t, "shared_experts.w2")
        scores, hidden, _ = draft.finish(step, weights, cfg, head=vocab.logits)
        routes = draft.prepare(int(scores.argmax()), hidden, cache, weights, cfg)[-1]
        yield Case(expected, pos, step, (x, ids, shared), slots, common, scores, hidden, routes)


def evaluate(case, output, weights, cfg):
    cache, residual, _, _, gains, ids = case.step
    slots = output[:-DIM].reshape(1, SLOTS, LATENT).bfloat16()
    common = output[-DIM:].view(1, DIM).bfloat16()
    t = sub(weights, PREFIX)
    mixed = (slots.float() * gains[..., None]).sum(1).bfloat16()
    norm = cpu.rms(mixed, t["routed_expert_norm.weight"], cfg["norm_eps"])
    routed = cpu.linear(norm, t, "routed_expert_up_proj")
    hidden = cpu.rms(residual + (routed + common), weights["mtp_norm.weight"], cfg["norm_eps"])
    scores = vocab.logits(hidden, weights["output.weight"])
    token, ref = int(scores.argmax()), int(case.scores.argmax())
    routes = draft.prepare(token, hidden, cache, weights, cfg)[-1]
    error = scores.log_softmax(1) - case.scores.log_softmax(1)
    return dict(
        history=case.history,
        position=case.position,
        ids=ids.tolist(),
        slots=drift(slots, case.slots),
        shared=drift(common, case.common),
        hidden=drift(hidden, case.hidden),
        token=token,
        reference=ref,
        routes=routes.tolist(),
        expected_routes=case.routes.tolist(),
        max_logit=(scores - case.scores).abs().max().item(),
        chosen=abs(error[0, ref].item()),
    )


def passed(row):
    return (
        row["token"] == row["reference"]
        and row["routes"] == row["expected_routes"]
        and row["chosen"] <= 0.1
        and row["max_logit"] <= 0.1
        and all(row[k]["max_relative_l2"] <= 0.01 for k in ("slots", "shared", "hidden"))
    )


def logical(inputs, weights, *, prefix=PREFIX):
    graphs = [FeedForwardGraph(weights, r, prefix=prefix) for r in range(RANKS)]
    results = [reductions([g.apply(*args) for g in graphs]) for args in inputs]
    restored = reductions([g.apply(*inputs[0]) for g in graphs])
    if not all(torch.equal(value, results[0][key]) for key, value in restored.items()):
        raise ValueError("Stale logical graph")
    return results


def setup():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", nargs=2, action="append", required=True, metavar=("DIR", "SHA256"))
    args = parser.parse_args()
    args.output.mkdir()
    cfg, weights, lock = store.load(args.root, "flash")
    samples = [
        case for folder, sha256 in args.history for case in cases(Path(folder), sha256, weights, cfg, lock)
    ]
    if len({tuple(c.inputs[1].flatten().tolist()) for c in samples}) < 2:
        raise ValueError("Expected changing routes")
    return args, cfg, weights, samples


def report(path, samples, results, weights, cfg):
    rows = []
    for case, outputs in zip(samples, results, strict=True):
        for name, value in outputs.items():
            row = dict(order=name, **evaluate(case, value, weights, cfg))
            rows.append(row)
            save(path, rows)
            if not passed(row):
                raise ValueError(f"Failed {name} at position {case.position}")
    print(f"Passed {len(rows)} MTP comparisons", flush=True)


if __name__ == "__main__":
    args, cfg, weights, samples = setup()
    results = logical([case.inputs for case in samples], weights)
    report(args.output / "logical.json", samples, results, weights, cfg)
