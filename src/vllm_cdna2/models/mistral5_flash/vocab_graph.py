"""One-token Flash vocabulary graph. Only one score and ID per rank cross RCCL."""

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.inkling2.draft_cpu import local_pair
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.expert_graph import fp32
from vllm_cdna2.models.mistral5_flash.history import SCORE_TOLERANCE
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, RANKS
from vllm_cdna2.models.mistral5_nano import vocab_head as head

DIRECT = "direct_bf16"
VOCAB = 262144
ROWS = VOCAB // RANKS


def modes(direct):
    a, b = (head.CACHED_FP32, DIRECT) if direct else (head.OFF, head.CACHED_FP32)
    return a, b, b, a


def logits_for(hidden, module, mode):
    if mode != DIRECT:
        return head.logits(hidden, module, mode)
    w = module.weight
    if (
        hidden.shape != (1, DIM)
        or w.shape != (ROWS, DIM)
        or hidden.device != w.device
        or hidden.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not w.is_contiguous()
    ):
        raise ValueError("Invalid direct vocabulary projection")
    return fp32(hidden, w)


def winner(pairs):
    # All IDs fit exactly in FP32. Rank order matches the increasing global ID
    # order, so the first maximum also breaks ties across shards.
    value, index = pairs[:, 0].max(dim=0, keepdim=True)
    return value, pairs[:, 1].index_select(0, index).int()


class VocabularyGraph:
    def __init__(self, module, mode, rank):
        if (
            module.weight.shape != (ROWS, DIM)
            or module.weight.dtype != torch.bfloat16
            or rank not in range(RANKS)
        ):
            raise ValueError("Invalid vocabulary shard")
        self.hidden = torch.zeros((1, DIM), device=module.weight.device, dtype=torch.bfloat16)
        self.pairs = torch.empty((RANKS, 2), dtype=torch.float32, device=module.weight.device)

        def project():
            logits = logits_for(self.hidden, module, mode)
            score, token = local_pair(logits, rank * ROWS, ROWS)
            dist.all_gather_into_tensor(self.pairs, torch.stack((score, token.float()), dim=1))
            return logits, *winner(self.pairs)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                project()
        stream.synchronize()
        dist.barrier()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.logits, self.score, self.token = project()
        dist.barrier()

    def apply(self, row):
        self.hidden.copy_(row)
        self.logits.fill_(float("nan"))
        self.token.fill_(-1)
        self.score.fill_(float("nan"))
        self.graph.replay()
        return self.logits.cpu(), self.score.item(), self.token.item()


def compare(actual, expected, score, token):
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Nonfinite vocabulary logits")
    if token != int(expected.argmax()) or token != int(actual.argmax()) or score != actual[token].item():
        raise ValueError(f"Incorrect global score or ID {token} vs {int(expected.argmax())}")
    error = (actual.double().log_softmax(0) - expected.double().log_softmax(0)).abs()
    if error.max() > SCORE_TOLERANCE:
        raise ValueError(f"Maximum vocabulary log-probability error {error.max().item()}")
    return dict(token=token, max_error=error.max().item(), chosen_error=error[token].item())


def verify(graph, hidden, reference):
    joined = torch.empty((RANKS, ROWS), dtype=torch.float32, device="cuda")
    checks = []
    for i in [*range(len(hidden)), 0]:
        local, score, token = graph.apply(hidden[i : i + 1])
        # Full logits are gathered only by the untimed verifier outside capture.
        dist.all_gather_into_tensor(joined, graph.logits)
        checks.append(compare(joined.flatten().cpu(), reference[i], score, token))
        if len(checks) == 1:
            first = local
        elif i == 0 and not torch.equal(local, first):
            raise ValueError("Stale vocabulary replay")
    return checks


def worker(rank, root, hidden, reference, output, uri, direct):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    _, weights, _ = store.load(root, "flash")
    module = torch.nn.Module()
    module.register_buffer("weight", weights["output.weight"].chunk(RANKS)[rank].cuda())
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=10)
    )
    try:
        results = []
        for mode in modes(direct):
            torch.cuda.reset_peak_memory_stats()
            head.prepare(module, head.OFF if mode == DIRECT else mode)
            graph = VocabularyGraph(module, mode, rank)
            try:
                checks = verify(graph, hidden, reference)
                dist.barrier()
                results.append(
                    dict(
                        mode=mode,
                        checks=checks,
                        cache=head.receipt(module)["cache_bytes"],
                        peak=torch.cuda.max_memory_allocated(),
                        diagnostic=diagnostic(graph.graph),
                    )
                )
            finally:
                torch.cuda.synchronize()
                graph.graph.reset()
                del graph
                head.release(module)
            dist.barrier()
        save(output / f"rank-{rank}.json", results)
    finally:
        dist.destroy_process_group()


def references(histories, root):
    _, weights, lock = store.load(root, "flash")
    hidden = []
    expected = []
    for folder, checksum in histories:
        path = Path(folder) / "manifest.json"
        tensor = Path(folder) / "history.safetensors"
        trace = read(path)
        if (
            sha(path) != checksum
            or sha(tensor) != trace["hidden_sha256"]
            or trace["revision"] != lock["revision"]
            or trace["draft"] != digest(lock)
        ):
            raise ValueError("Unverified target history")
        for record, x in zip(trace["rows"], load_file(str(tensor))["hidden"], strict=True):
            scores = vocab.logits(x[None], weights["output.weight"])[0]
            if "token" in record and int(scores.argmax()) != record["token"]:
                raise ValueError("Changed target fixture")
            hidden.append(x)
            expected.append(scores)
    if len(hidden) < 2:
        raise ValueError("Expected changing target rows")
    hidden.append(torch.zeros_like(hidden[0]))
    expected.append(torch.zeros_like(expected[0]))
    return torch.stack(hidden), torch.stack(expected)


def run(args):
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected all eight MI250 GCDs")
    args.output.mkdir()
    hidden, reference = references(args.history, args.root)
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(
            worker, (args.root, hidden, reference, args.output, uri, args.direct), nprocs=RANKS
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--history", nargs=2, action="append", required=True)
    cli.add_argument("--direct", action="store_true")
    run(cli.parse_args())
