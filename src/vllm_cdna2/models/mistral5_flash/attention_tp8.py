"""Diagnostic Flash attention. Split queries and output columns, replicate FP8 caches."""

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from vllm_cdna2.io import save, sha
from vllm_cdna2.models.mistral5_flash import attention_graph as attention
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, RANKS, drift
from vllm_cdna2.models.mistral5_flash.rccl_graphs import shutdown
from vllm_cdna2.models.mistral5_flash.target_graph import fp32


def split(t, rank):
    if type(rank) is not int or rank not in range(RANKS):
        raise ValueError("Invalid rank")
    result = t.copy()
    for part, axis in (("wq", 0), ("wo", 1)):
        key = f"attention.{part}.weight"
        w = t[key]
        if w.dtype != torch.bfloat16 or w.shape != ((8192, DIM) if axis == 0 else (DIM, 8192)):
            raise ValueError("Unexpected Flash projection")
        result[key] = w.chunk(RANKS, axis)[rank].contiguous()
    return result


class Sharded(attention.Attention):
    heads = 32 // RANKS

    def __init__(self, t, limit, rank, *, capture=True):
        super().__init__(split(t, rank), limit, capture=capture)

    def readout(self, x):
        result = fp32(x, self.t["attention.wo.weight"])
        dist.all_reduce(result)
        return result.bfloat16()


def local(values, rank):
    q, kv, key, y, out = values
    return q.chunk(RANKS)[rank], kv, key, y.chunk(RANKS)[rank], out


def compare(values, control, rank):
    expected = local(control, rank)
    if not all(torch.equal(a, b) for a, b in zip(values[:4], expected[:4], strict=True)):
        raise ValueError("Changed query, KV, index key or per-head output")
    error = drift(values[-1], expected[-1])
    if error["max_relative_l2"] > 0.01:
        raise ValueError(f"Changed residual {error}")
    return error


def worker(rank, weights, samples, limit, output, uri):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=5)
    )
    graphs = []
    try:
        stats = dict(rank=rank, memory=[], checks=[], diagnostic=[])
        runs = []
        for sharded in (False, True):
            dist.barrier()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            if sharded:
                cases = [[(x, local(ref, rank)) for x, ref in rows] for rows in samples]
                graph = Sharded(weights, limit, rank)
            else:
                cases = samples
                graph = attention.Attention(weights, limit)
            graphs.append(graph)
            dist.barrier()
            stats["memory"].append(
                dict(
                    retained=torch.cuda.memory_allocated() - before,
                    peak=torch.cuda.max_memory_allocated() - before,
                )
            )
            saved = {}
            stats["checks"].append(attention.verify(graph, cases, saved=saved))
            runs.append(saved)
        control, trial = runs
        stats["slices"] = [compare(trial[k], v, rank) for k, v in control.items()]
        actual = torch.stack([r[-1] for r in trial.values()])
        first = actual.cuda()
        dist.broadcast(first, src=0)
        if not torch.equal(actual, first.cpu()):
            raise ValueError("Residuals differ across ranks")
        for i in (0, 1, 1, 0):
            graph = graphs[i]
            graph.apply(samples[0][-1][0], 0, len(samples[0]) - 1)
            dist.barrier()
            stats["diagnostic"].append(dict(sharded=bool(i), **diagnostic(graph.graph)))
        save(output / f"rank-{rank}.json", stats)
        dist.barrier()
    finally:
        shutdown(rank, graphs)


def run(args):
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected all eight MI250 GCDs")
    if sha(args.reference) != args.sha256:
        raise ValueError("Unexpected attention fixture")
    w, samples, limit = torch.load(args.reference, weights_only=True, map_location="cpu")
    if list(map(len, samples)) != [8, 7]:
        raise ValueError("Expected both frozen Flash histories")
    args.output.mkdir()
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(worker, (w, samples, limit, args.output, uri), nprocs=RANKS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("output", type=Path)
    run(cli.parse_args())
