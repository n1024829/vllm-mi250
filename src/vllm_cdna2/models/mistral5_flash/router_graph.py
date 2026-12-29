"""Opt-in Flash selector comparison on fixed MTP gate logits and expert inputs."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import PREFIX, RANKS, report, setup
from vllm_cdna2.models.mistral5_flash.rccl_graphs import CollectiveGraph


def select(logits, bias, *, fused=False):
    if fused:
        from vllm_cdna2.models.mistral5_nano.ordered_router_fused import launch_flash

        return launch_flash(logits, bias)
    ids = (logits + bias).argsort(dim=-1, descending=True, stable=True)[:, :10]
    scores = logits.sigmoid().gather(1, ids)
    return scores / scores.sum(1, keepdim=True) * 3.16, ids.int()


def check(gains, ids, expected, ordered):
    if not torch.equal(ids, ordered):
        raise ValueError(f"Changed expert order {ids.tolist()} vs {ordered.tolist()}")
    torch.testing.assert_close(gains, expected, rtol=0, atol=1e-6)
    if not torch.isfinite(gains).all() or abs(gains.sum().item() - 3.16) > 1e-6:
        raise ValueError("Invalid normalized gains")
    return (gains - expected).abs().max().item()


class RoutedGraph(CollectiveGraph):
    """The selector feeds W1 and W2 inside the captured graph. No host route copies."""

    def __init__(self, weights, rank, *, fused):
        self.fused = fused
        self.logits = torch.zeros((1, 512), dtype=torch.float32, device="cuda")
        self.bias = torch.zeros(512, dtype=torch.float32, device="cuda")
        super().__init__(weights, rank)

    def _run(self):
        self.gains, self.ids = select(self.logits, self.bias, fused=self.fused)
        super()._run()

    def dispatch(self, x, shared, logits, bias):
        self.x.copy_(x)
        self.shared.copy_(shared)
        self.logits.copy_(logits)
        self.bias.copy_(bias)
        self.output.fill_(float("nan"))
        self.ids.fill_(0)
        self.gains.fill_(float("nan"))
        self.replay()
        return self.output.cpu(), self.gains.cpu(), self.ids.cpu()


def fixtures(samples, weights, moe):
    if (moe["router_bias_space"], moe["num_experts"], moe["num_experts_per_tok"], moe["routed_scale"]) != (
        "logit",
        512,
        10,
        3.16,
    ):
        raise ValueError("Unsupported Flash router")
    w = weights[PREFIX + "gate.weight"].float()
    bias = weights[PREFIX + "router_biases"].clone()
    rows = []
    for case in samples:
        x, ids, shared = case.inputs
        logits = torch.nn.functional.linear(case.step[3].float(), w)
        rows.append((x, shared, logits, bias, case.step[4], ids))
    # Exercise exact ties and a pair whose order reverses with score-space bias.
    for value in (0, 4):
        logits, offset = torch.zeros_like(logits), torch.zeros_like(bias)
        logits[0, 0], offset[1] = value, value / 4
        gains, ids = cpu.route(logits, offset, moe)
        rows.append((x, shared, logits, offset, gains, ids))
    return rows + [rows[0]]


def verify(graphs, rows):
    errors = []
    outputs = []
    for x, shared, logits, bias, expected, ordered in rows:
        pair = [g.dispatch(x, shared, logits, bias) for g in graphs]
        errors.append([check(gains, ids, expected, ordered) for _, gains, ids in pair])
        if not torch.equal(pair[0][0], pair[1][0]) or not torch.isfinite(pair[0][0]).all():
            raise ValueError("Changed expert dispatch")
        outputs.append(torch.cat([pair[0][0], *(g.flatten() for _, g, _ in pair)]))
    if not torch.equal(outputs[0], outputs[-1]):
        raise ValueError("Stale selector graph")
    return torch.stack(outputs), errors


def worker(rank, root, rows, output, uri):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    _, weights, _ = store.load(root, "flash")
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=10)
    )
    try:
        graphs = []
        for fused in (False, True):
            dist.barrier()
            graphs.append(RoutedGraph(weights, rank, fused=fused))
        dist.barrier()
        results, errors = verify(graphs, rows)
        reference = results.cuda()
        dist.broadcast(reference, src=0)
        if not torch.equal(results, reference.cpu()):
            raise ValueError("Rank disagreement")
        if rank == 0:
            save_file({"values": results}, str(output / "results.safetensors"))
        times = []
        for i in (0, 1, 1, 0):
            dist.barrier()
            times.append(dict(fused=bool(i), **diagnostic(graphs[i])))
        save(
            output / f"rank-{rank}.json",
            dict(rank=rank, errors=errors, diagnostic=times, peak_reserved=torch.cuda.max_memory_reserved()),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run():
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected all eight MI250 GCDs")
    args, cfg, weights, samples = setup()
    rows = fixtures(samples, weights, cfg["moe"])
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(worker, (args.root, rows, args.output, uri), nprocs=RANKS)
    values = load_file(str(args.output / "results.safetensors"))["values"][: len(samples)]
    # Only the selector changes. Score both gain vectors on the same captured projections.
    for name, gains in (("sort", values[:, -20:-10]), ("fused", values[:, -10:])):
        cases = [
            replace(case, step=(*case.step[:4], gain[None], case.step[-1]))
            for case, gain in zip(samples, gains, strict=True)
        ]
        report(args.output / f"{name}.json", cases, [{name: v[:-20]} for v in values], weights, cfg)


if __name__ == "__main__":
    run()
