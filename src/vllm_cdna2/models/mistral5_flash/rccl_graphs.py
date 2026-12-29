"""One-node Flash graph diagnostic. Compare captured RCCL with the logical TP8 control."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import (
    DIM,
    LATENT,
    RANKS,
    SIZE,
    SLOTS,
    FeedForwardGraph,
    drift,
    logical,
    report,
    setup,
)


class CollectiveGraph(FeedForwardGraph):
    def _run(self):
        super()._run()
        dist.all_reduce(self.output)


def check_sums(actual, control):
    if (
        actual.shape != (SIZE,)
        or control.shape != actual.shape
        or actual.dtype != control.dtype
        or actual.dtype != torch.float32
    ):
        raise ValueError("Invalid collective payload")
    slots = drift(actual[:-DIM].view(SLOTS, LATENT), control[:-DIM].view(SLOTS, LATENT))
    shared = drift(actual[-DIM:], control[-DIM:])
    if max(slots["max_relative_l2"], shared["max_relative_l2"]) > 1e-5:
        raise ValueError(f"FP32 collective mismatch {slots} {shared}")
    return dict(slots=slots, shared=shared)


def collective_latency(rank):
    # Repeated SUMs of zero keep the payload finite without adding a fill to the timing.
    buf = torch.zeros(SIZE, device="cuda", dtype=torch.float32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            dist.all_reduce(buf)
    stream.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        dist.all_reduce(buf)
    dist.barrier()
    buf.fill_(rank + 1)
    graph.replay()
    if not (buf == RANKS * (RANKS + 1) // 2).all():
        raise ValueError("Incorrect collective sentinel")
    buf.zero_()
    dist.barrier()
    return diagnostic(graph)


def shutdown(rank, graphs):
    # A captured collective retains its communicator. Release every executable
    # while the process group is still alive, before RCCL finalization.
    try:
        if rank == 0:
            print("Releasing captured collectives", flush=True)
        torch.cuda.synchronize()
        for graph in reversed(graphs):
            graph.graph.reset()
    finally:
        if rank == 0:
            print("Destroying process group", flush=True)
        dist.destroy_process_group()
    if rank == 0:
        print("Process group closed", flush=True)


def worker(rank, root, inputs, control, previous, directory, uri):
    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    if "MI250" not in props.name or "gfx90a" not in props.gcnArchName:
        raise RuntimeError("Expected MI250")
    _, weights, _ = store.load(root, "flash")
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=10)
    )
    graphs = []
    try:
        dist.barrier()
        graph = CollectiveGraph(weights, rank)
        graphs.append(graph)
        dist.barrier()
        outputs = []
        checks = []
        for i, (args, reference) in enumerate(zip(inputs, control, strict=True)):
            value = graph.apply(*args)
            checks.append(check_sums(value, reference))
            if previous is not None and not torch.equal(value, previous[i]):
                raise ValueError(f"Changed after restart on rank {rank}, input {i}")
            outputs.append(value)
        if not torch.equal(graph.apply(*inputs[0]), outputs[0]):
            raise ValueError("Stale replay")
        stack = torch.stack(outputs)
        first = stack.cuda()
        dist.broadcast(first, src=0)
        if not torch.equal(stack, first.cpu()):
            raise ValueError("Ranks disagree")
        if rank == 0:
            save_file({"outputs": stack}, str(directory / "replays.safetensors"))
        dist.barrier()
        stats = dict(
            rank=rank,
            device=props.name,
            arch=props.gcnArchName,
            peers=[r for r in range(RANKS) if r != rank and torch.cuda.can_device_access_peer(rank, r)],
            checks=checks,
            reserved=torch.cuda.max_memory_reserved(),
            collective_bytes=graph.output.nbytes,
        )
        # Only time a restart that reproduces the already scored first run exactly.
        if previous is not None:
            stats["collective_diagnostic"] = collective_latency(rank)
            dist.barrier()
            stats["feed_forward_with_collective_diagnostic"] = diagnostic(graph)
        save(directory / f"rank-{rank}.json", stats)
        dist.barrier()
    finally:
        shutdown(rank, graphs)


def run():
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected eight ROCm devices")
    args, cfg, weights, samples = setup()
    inputs = [case.inputs for case in samples]
    results = logical(inputs, weights)
    report(args.output / "logical.json", samples, results, weights, cfg)
    control = torch.stack([row["serial"] for row in results])
    previous = None
    for name in ("initial", "restart"):
        directory = args.output / name
        directory.mkdir()
        with TemporaryDirectory() as tmp:
            uri = (Path(tmp) / "store").as_uri()
            torch.multiprocessing.spawn(
                worker, (args.root, inputs, control, previous, directory, uri), nprocs=RANKS
            )
        previous = load_file(str(directory / "replays.safetensors"))["outputs"]
        report(directory / "rccl.json", samples, [dict(rccl=row) for row in previous], weights, cfg)


if __name__ == "__main__":
    run()
