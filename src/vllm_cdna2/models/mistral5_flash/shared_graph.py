"""Diagnostic graph comparison for Flash shared W1 and W2 on MI250."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_flash.check_expert_graph import compare, diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, RANKS, WIDTH, report, setup
from vllm_cdna2.models.mistral5_flash.rccl_graphs import CollectiveGraph, shutdown


def project(x, weight, out):
    """Use the shared kernel with a single row and no expanded FP32 matrix."""
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    n, k = weight.shape
    if (
        (n, k) not in ((DIM, WIDTH), (WIDTH, DIM))
        or x.shape != (1, k)
        or out.shape != (1, n)
        or x.dtype != cpu.BF
        or weight.dtype != cpu.BF
        or out.dtype != torch.float32
        or not all(t.is_contiguous() and t.device == x.device for t in (x, weight, out))
    ):
        raise ValueError("Invalid shared projection operands")
    params = model.schedule(n, k, "bf16", 1)
    # BF16 mode does not read scales or routing. Reuse an existing dummy pointer.
    launch.ops.gemv[(1, n // params["BN"])](
        x, weight, x, x, out, FP32_PARTIAL=True, **params, **launch.OPTIONS
    )


class DirectShared(CollectiveGraph):
    def __init__(self, weights, rank):
        self.preactivation = torch.empty((1, WIDTH), dtype=torch.float32, device="cuda")
        super().__init__(weights, rank)

    def _shared(self):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        project(self.shared, self.first, self.preactivation)
        launch.prepare(self.preactivation.bfloat16(), self.common_table, self.active, activate=True, mx=False)
        project(self.active, self.second, self.output[-DIM:].view(1, DIM))


def branch_graph(graph):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            graph._shared()
    stream.synchronize()
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        graph._shared()
    return capture


def check_branches(control, trial, branches):
    for branch in branches:
        branch.replay()
    expected = control.shared.float() @ control.first.float().T
    first = compare(trial.preactivation.cpu(), expected.cpu())
    for graph, values in ((control, expected), (trial, trial.preactivation)):
        active = cpu.activate(values.cpu().bfloat16(), 16.0, routed=False)
        if not torch.equal(active, graph.active.cpu()):
            raise ValueError("Unexpected shared activation")
    # Keep W2 operands identical even when W1 rounding differs.
    expected = trial.active.float() @ control.second.float().T
    second = compare(trial.output[-DIM:].view(1, DIM).cpu(), expected.cpu())
    return dict(first=first, second=second)


def verify_pair(control, trial):
    if not torch.equal(control[:-DIM], trial[:-DIM]):
        raise ValueError("Routed slot changed")
    if not torch.isfinite(control).all() or not torch.isfinite(trial).all():
        raise ValueError("Nonfinite projection")


def replay(graphs, branches, inputs):
    results = []
    errors = []
    for args in [*inputs, inputs[0]]:
        pair = [g.apply(*args) for g in graphs]
        verify_pair(*pair)
        results.append(torch.stack(pair))
        errors.append(check_branches(*graphs, branches))
    if not torch.equal(results.pop(), results[0]):
        raise ValueError("Stale shared graph")
    return torch.stack(results), errors


def worker(rank, root, inputs, directory, previous, uri):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    _, weights, _ = store.load(root, "flash")
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=10)
    )
    graphs = []
    try:
        memory = []
        for cls in (CollectiveGraph, DirectShared):
            dist.barrier()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            graphs.append(cls(weights, rank))
            torch.cuda.synchronize()
            memory.append(
                dict(
                    retained=torch.cuda.memory_allocated() - before,
                    peak=torch.cuda.max_memory_allocated() - before,
                )
            )
        branches = [branch_graph(g) for g in graphs]
        dist.barrier()
        results, errors = replay(graphs, branches, inputs)
        reference = results.cuda()
        dist.broadcast(reference, src=0)
        if not torch.equal(results, reference.cpu()):
            raise ValueError("Ranks disagree")
        times = []
        if previous is None:
            if rank == 0:
                save_file({"values": results}, str(directory / "replays.safetensors"))
        else:
            if not torch.equal(previous, results):
                raise ValueError("Changed outputs after restart")
            for i in (0, 1, 1, 0):
                dist.barrier()
                shared = diagnostic(branches[i])
                dist.barrier()
                combined = diagnostic(graphs[i])
                times.append(dict(direct=bool(i), shared=shared, combined=combined))
        save(directory / f"rank-{rank}.json", dict(rank=rank, errors=errors, memory=memory, diagnostic=times))
        dist.barrier()
    finally:
        shutdown(rank, graphs)


def run():
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected eight MI250 GCDs")
    args, cfg, weights, samples = setup()
    inputs = [case.inputs for case in samples]
    previous = None
    for name in ("check", "timing"):
        directory = args.output / name
        directory.mkdir()
        with TemporaryDirectory() as tmp:
            uri = (Path(tmp) / "store").as_uri()
            torch.multiprocessing.spawn(worker, (args.root, inputs, directory, previous, uri), nprocs=RANKS)
        if previous is None:
            previous = load_file(str(directory / "replays.safetensors"))["values"]
            rows = [dict(control=a, direct=b) for a, b in previous]
            report(args.output / "shared.json", samples, rows, weights, cfg)


if __name__ == "__main__":
    run()
