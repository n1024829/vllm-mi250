"""One-node Flash TP8 residency and captured embedding checks. Opt-in, no serving."""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from vllm_cdna2.models.mistral5_flash.resident import RANKS, Checkpoint

KEY = "tok_embeddings.weight"
ROWS = 262144 // RANKS
WIDTH = 5632


def test_tokens(rows):
    # Alternate the first and last row of each partition, then restore the first input.
    return [t for i in range(RANKS) for t in (i * rows, (i + 1) * rows - 1)] + [0]


def contribution(local, token, rank):
    """Fixed shape. Only the owning rank contributes to the embedding sum."""
    rows = local.size(0)
    offset = token - rank * rows
    row = local.index_select(0, offset.clamp(0, rows - 1)).float()
    selected = torch.where((offset >= 0) & (offset < rows), row, 0.0)
    # The final lane changes on every replay and has a nonzero term on every rank.
    return torch.cat((selected.flatten(), token.float() + (rank + 1)))


def check_replays(local, reference, rank):
    import torch.distributed as dist

    token = torch.zeros(1, device=local.device, dtype=torch.long)

    def reduce_row():
        result = contribution(local, token, rank)
        dist.all_reduce(result)
        return result

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            reduce_row()
    stream.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = reduce_row()
    dist.barrier()
    tokens = test_tokens(local.size(0))
    for i, index in enumerate(tokens):
        token.fill_(index)
        output.fill_(float("nan"))
        graph.replay()
        actual = output.cpu()
        expected_sum = RANKS * index + RANKS * (RANKS + 1) // 2
        if actual[-1].item() != expected_sum or not torch.equal(actual[:-1], reference[i].float()):
            raise ValueError(f"Incorrect TP8 embedding or collective on rank {rank}, replay {i}")
    return len(tokens)


def cpu_rows(checkpoint):
    for name, (meta, entries) in checkpoint.files.items():
        if KEY in entries:
            from vllm_cdna2.models.mistral5_flash.resident import mapped

            path = checkpoint.root / name
            tensors = dict(mapped(path, meta, {KEY: entries[KEY]}, checkpoint.stamps[name]))
            table = tensors[KEY]
            if table.shape != (ROWS * RANKS, WIDTH) or table.dtype != torch.bfloat16:
                raise ValueError("Unexpected Flash embedding layout")
            rows = table[test_tokens(ROWS)]
            if not torch.isfinite(rows).all():
                raise ValueError("Nonfinite reference embeddings")
            return rows
    raise ValueError("Missing Flash embeddings")


def preflight_table():
    # The preflight uses exactly representable BF16 values and no model weights.
    return (torch.arange(2 * RANKS * WIDTH).reshape(2 * RANKS, WIDTH) % 251).bfloat16()


def worker(rank, checkpoint, reference, directory, rendezvous):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    if "MI250" not in props.name or props.gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("Expected MI250 gfx90a")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    if checkpoint is None:
        local = preflight_table().chunk(RANKS)[rank].cuda()
        weights = {KEY: local}
    else:
        weights = checkpoint.load(rank, "cuda", verify=True)
        local = weights[KEY]
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    print(f"Rank {rank} loaded {len(weights)} buffers in {seconds:.2f} s", flush=True)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=RANKS, timeout=timedelta(minutes=20)
    )
    try:
        # Keep every bank resident until all ranks have sampled memory.
        dist.barrier()
        replays = check_replays(local, reference, rank)
        peers = [i for i in range(RANKS) if i != rank and torch.cuda.can_device_access_peer(rank, i)]
        dist.barrier()
        free, total = torch.cuda.mem_get_info()
        result = dict(
            rank=rank,
            device=props.name,
            arch=props.gcnArchName,
            peers=peers,
            replays=replays,
            load_seconds=seconds,
            buffers=len(weights),
            payload=sum(t.nbytes for t in weights.values()),
            allocated=torch.cuda.memory_allocated(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            free=free,
            total=total,
        )
        (directory / f"rank-{rank}.json").write_text(json.dumps(result))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run(root, output):
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected all eight MI250 GCDs")
    output.mkdir(exist_ok=False)
    if root is None:
        checkpoint = None
        reference = preflight_table()[test_tokens(2)]
    else:
        checkpoint = Checkpoint(root)
        reference = cpu_rows(checkpoint)
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(worker, (checkpoint, reference, output, uri), nprocs=RANKS)
    reports = [json.loads((output / f"rank-{i}.json").read_text()) for i in range(RANKS)]
    for i, report in enumerate(reports):
        if report["rank"] != i or report["replays"] != len(reference):
            raise ValueError("Incomplete rank coverage")
        if checkpoint is not None and report["payload"] != checkpoint.expected:
            raise ValueError("Incomplete resident weights")
    summary = dict(
        preflight=root is None,
        torch=str(torch.__version__),
        hip=torch.version.hip,
        ranks=RANKS,
        replays=len(reference),
        minimum_free=min(r["free"] for r in reports),
        maximum_reserved=max(r["peak_reserved"] for r in reports),
    )
    (output / "summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--preflight", action="store_true")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.root, args.output)
