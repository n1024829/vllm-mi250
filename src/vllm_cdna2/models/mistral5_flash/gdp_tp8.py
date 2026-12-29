"""Opt-in Flash GDP benchmark. Five complete recurrent heads per GCD."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm_cdna2.io import save
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5_flash import gdp_graph as gdp
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, RANKS, drift
from vllm_cdna2.models.mistral5_flash.rccl_graphs import shutdown


def split(t, rank):
    if type(rank) is not int or rank not in range(RANKS):
        raise ValueError("Invalid rank")
    result = {}
    for key, value in t.items():
        if not key.startswith("attention."):
            result[key] = value
            continue
        axis = 1 if key == "attention.wo.weight" else 0
        if value.shape[axis] % gdp.HEADS:
            raise ValueError(f"Incomplete heads for {key}")
        part = value.chunk(RANKS, dim=axis)[rank].contiguous()
        if key in ("attention.w_decay.weight", "attention.w_beta.weight"):
            # Full groups of eight rows for GEMV. Slice before decay or sigmoid.
            part = F.pad(part, (0, 0, 0, (-len(part)) % 8))
        result[key] = part
    return result


def local_state(sample, rank):
    streams, conv, state = sample
    local = [part.chunk(RANKS, -1)[rank] for part in conv.split(gdp.PARTS, -1)]
    return streams, torch.cat(local, -1), state.chunk(RANKS)[rank]


class Sharded(gdp.LayerZero):
    heads = gdp.HEADS // RANKS
    parts = tuple(n // RANKS for n in gdp.PARTS)

    def __init__(self, t, cfg, rank, *, capture=True, fused=False):
        super().__init__(split(t, rank), cfg, fused=fused, capture=capture)

    @staticmethod
    def readout(x, weight):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        n, k = weight.shape
        if (n, k) != (DIM, 320) or x.shape != (1, k):
            raise ValueError("Invalid local Flash GDP output shape")
        params = model.schedule(n, k, "bf16", 1)
        out = x.new_empty((1, n), dtype=torch.float32)
        launch.ops.gemv[(1, n // params["BN"])](
            x, weight, x, x, out, FP32_PARTIAL=True, **params, **launch.OPTIONS
        )
        dist.all_reduce(out)
        return out.bfloat16()


def check_slice(actual, control, rank):
    ref = local_state(control, rank)
    if not torch.equal(actual[1], ref[1]) or not torch.equal(actual[2], ref[2]):
        raise ValueError("Changed convolution or recurrent state on a head slice")
    error = drift(actual[0], ref[0])
    if error["max_relative_l2"] > 0.01:
        raise ValueError(f"Changed residual {error}")
    return error


def worker(rank, checkpoint, samples, output, uri, fusion=False):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    cfg, t = checkpoint if fusion else gdp.load_layer(checkpoint)
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=10)
    )
    graphs = []
    try:
        stats = dict(rank=rank, memory=[], checks=[], diagnostic=[])
        runs = []
        for candidate in (False, True):
            sharded = fusion or candidate
            dist.barrier()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            if sharded:
                cases = [[(x, local_state(ref, rank)) for x, ref in rows] for rows in samples]
                graph = Sharded(t, cfg, rank, fused=fusion and candidate)
            else:
                cases = samples
                graph = gdp.LayerZero(t, cfg, fused=False)
            graphs.append(graph)
            dist.barrier()
            stats["memory"].append(
                dict(
                    retained=torch.cuda.memory_allocated() - before,
                    peak=torch.cuda.max_memory_allocated() - before,
                )
            )
            saved = {}
            stats["checks"].append(gdp.verify(graph, cases, saved=saved))
            runs.append(saved)
        control, trial = runs
        if fusion:
            stats["between"] = [gdp.compare(trial[key], ref) for key, ref in control.items()]
        else:
            stats["slices"] = [check_slice(trial[key], ref, rank) for key, ref in control.items()]
        actual = torch.stack([r[0] for r in trial.values()])
        first = actual.cuda()
        dist.broadcast(first, src=0)
        if not torch.equal(first.cpu(), actual):
            raise ValueError("Rank disagreement")
        for i in (0, 1, 1, 0):
            graph = graphs[i]
            graph.src.fill_(0)
            graph.dst.fill_(1)
            graph.streams.copy_(samples[1][0][0])
            dist.barrier()
            stats["diagnostic"].append(
                dict(sharded=fusion or bool(i), fused=fusion and bool(i), **diagnostic(graph.graph))
            )
        save(output / f"rank-{rank}.json", stats)
        dist.barrier()
    finally:
        shutdown(rank, graphs)


def run(args):
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected all eight MI250 GCDs")
    args.output.mkdir()
    cfg, t = gdp.load_layer(args.checkpoint)
    samples = gdp.references(args.history, args.root, t, cfg)
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(worker, (args.checkpoint, samples, args.output, uri), nprocs=RANKS)


if __name__ == "__main__":
    run(gdp.arguments())
