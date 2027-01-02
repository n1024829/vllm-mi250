"""Check an opt-in resident TP8 target graph against two authenticated CPU histories."""

import argparse
import statistics
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu_ops
from vllm_cdna2.models.mistral5.mistral5_probe import fingerprint
from vllm_cdna2.models.mistral5_flash.attention_graph import PAGE
from vllm_cdna2.models.mistral5_flash.history import SCORE_TOLERANCE
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, RANKS, drift
from vllm_cdna2.models.mistral5_flash.rccl_graphs import shutdown
from vllm_cdna2.models.mistral5_flash.resident import Checkpoint
from vllm_cdna2.models.mistral5_flash.target_graph import Target
from vllm_cdna2.models.mistral5_flash.vocab_graph import ROWS


def histories(paths):
    _, lock = model.fixture("flash", draft=True)
    draft = digest(read(DATA / "mistral5-flash-full.lock.json"))
    result = []
    for folder, checksum in paths:
        path = Path(folder) / "manifest.json"
        tensor = Path(folder) / "history.safetensors"
        trace = read(path)
        if (
            sha(path) != checksum
            or sha(tensor) != trace["hidden_sha256"]
            or trace["revision"] != lock["revision"]
            or trace["target_lock"] != digest(lock)
            or trace["draft"] != draft
        ):
            raise ValueError("Unverified Flash history")
        rows = trace["rows"]
        hidden = load_file(str(tensor))["hidden"]
        if (
            not 2 <= len(rows) <= PAGE
            or hidden.shape != (len(rows), DIM)
            or hidden.dtype != torch.bfloat16
            or len(trace["tokens"]) != len(rows) + 1
        ):
            raise ValueError("Invalid history size or type")
        for i, row in enumerate(rows):
            if (
                i != row["position"]
                or trace["tokens"][i] != row["input_id"]
                or fingerprint(hidden[i]) != row["hidden"]
                or ("token" in row) != (i >= len(trace["prompt_ids"]) - 1)
                or (
                    "token" in row
                    and (row["token"] != trace["tokens"][i + 1] or (row["token"] == 2 and i + 1 < len(rows)))
                )
            ):
                raise ValueError("Inconsistent target history")
        result.append((rows, hidden))
    if len(result) != 2 or paths[0][1] == paths[1][1]:
        raise ValueError("Expected distinct code and text histories")
    return result


def compare(row, expected, hidden, routes, logits, control, token):
    if not torch.isfinite(logits).all() or not torch.isfinite(control).all():
        raise ValueError("Nonfinite target logits")
    logp = logits.double().log_softmax(0)
    error = (logp - control.double().log_softmax(0)).abs().max().item()
    change = drift(hidden, expected)
    chosen = abs(logp[token].item() - row["reference"]) if "token" in row else None
    result = dict(
        position=row["position"],
        token=token,
        expected=row.get("token"),
        routes=digest(routes),
        expected_routes=row["routes"],
        hidden=change,
        vocabulary_error=error,
        chosen_error=chosen,
    )
    result["passed"] = (
        result["routes"] == row["routes"]
        and change["max_relative_l2"] <= 0.01
        and error <= SCORE_TOLERANCE
        and token == int(logits.argmax()) == int(control.argmax())
        and (chosen is None or (chosen <= 0.10 and row["token"] == token))
    )
    return result


def gather(local):
    result = local.new_empty((RANKS, ROWS))
    dist.all_gather_single(result, local.view(1, ROWS))
    return result.flatten().cpu()


def slot_bytes(graph, slot):
    """Snapshot every byte of an inactive slot outside capture."""
    parts = []
    for mixer, _ in graph.layers:
        if mixer is None:
            continue
        if hasattr(mixer, "pages"):
            parts.append(mixer.pages.cache[slot].flatten())
        else:
            parts.extend(x[slot].view(torch.uint8).flatten() for x in (mixer.conv, mixer.state))
    return torch.cat(parts)


def seed_unused_pages(graph):
    """Make accidental reads beyond the live prefix visible after reset."""
    key = cpu_ops.fp8_rows(torch.ones(1, 128).bfloat16())[0]
    kv = cpu_ops.fp8_rows(torch.full((1, 512), -2.0).bfloat16())[0]
    for mixer, _ in graph.layers:
        if hasattr(mixer, "pages"):
            pages = mixer.pages
            pages.keys.copy_(key[:128])
            pages.scales.copy_(key[128:].view(torch.float32))
            pages.kv.copy_(kv)


def verify(graph, samples, report):
    # Independent untimed scoring on the same hidden input, using the local
    # publisher shard. No host weights or score gathering in the captured path.
    weight = graph.head.weight.cpu()
    saved = {}
    checks = []
    for order in ((0, 1), (1, 0)):
        graph.clear()
        if order[0] == 1:
            seed_unused_pages(graph)
        for pos in range(max(len(rows) for rows, _ in samples)):
            for slot in order:
                rows, hidden = samples[slot]
                if pos >= len(rows):
                    continue
                row = rows[pos]
                inactive = slot_bytes(graph, 1 - slot)
                h, ids, local, decision = graph.decode(row["input_id"], slot)
                token = int(decision.item())
                actual = h.cpu()
                routes = dict(zip(graph.route_layers, ids.cpu().tolist(), strict=True))
                logits = gather(local)
                cpu = torch.cat([torch.mv(tile.float(), actual[0].float()) for tile in weight.split(512)])
                control = gather(cpu.cuda())
                result = compare(row, hidden[pos : pos + 1], actual, routes, logits, control, token)
                result["isolated"] = torch.equal(inactive, slot_bytes(graph, 1 - slot))
                result["hidden_sha256"] = fingerprint(actual)
                result["logits_sha256"] = fingerprint(logits)
                signature = (result["hidden_sha256"], result["logits_sha256"], result["routes"], token)
                result["restored"] = saved.setdefault((slot, pos), signature) == signature
                checks.append(dict(slot=slot, **result))
                if not result["passed"] or not result["restored"] or not result["isolated"]:
                    save(report, dict(checks=checks, failed_routes=routes))
                    raise ValueError(f"Target discrepancy in slot {slot} at position {pos}")
                if "token" in row:
                    graph.commit(slot, token)
    return checks


def continuation(rows):
    decisions = [row["token"] for row in rows if "token" in row]
    prompt = [row["input_id"] for row in rows[: len(rows) - len(decisions) + 1]]
    if (
        len(decisions) < 2
        or 2 in decisions[:-1]
        or prompt + decisions[:-1] != [row["input_id"] for row in rows]
    ):
        raise ValueError("Invalid greedy continuation")
    return prompt, decisions


def diagnostic(graph, samples):
    """Fixed-length greedy continuation. No CPU decisions in the timed region."""
    results = []
    for order in ((0, 1), (1, 0)):
        times = [[], []]
        for _ in range(10):
            for slot in order:
                prompt, expected = continuation(samples[slot][0])
                graph.clear()
                tokens = torch.empty(len(expected), device="cuda", dtype=torch.int32)
                for token in prompt:
                    first = graph.decode(token, slot)[-1]
                tokens[:1].copy_(first)
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                dist.barrier()
                start.record()
                for i in range(1, len(expected)):
                    tokens[i : i + 1].copy_(graph.advance(slot)[-1])
                end.record()
                end.synchronize()
                if tokens.tolist() != expected:
                    raise ValueError(f"Greedy mismatch for slot {slot} {tokens.tolist()} vs {expected}")
                times[slot].append(start.elapsed_time(end) / (len(expected) - 1))
        for slot in order:
            values = times[slot]
            results.append(
                dict(
                    order=order,
                    slot=slot,
                    samples_ms=values,
                    median_ms=statistics.median(values),
                    min_ms=min(values),
                    max_ms=max(values),
                )
            )
    return results


def worker(rank, checkpoint, samples, output, uri, options):
    torch.cuda.set_device(rank)
    if torch.cuda.get_device_properties(rank).gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("Expected gfx90a")
    torch.cuda.reset_peak_memory_stats()
    cfg = model.fixture("flash")[0]["config"]
    # The temporary mapping releases redundant QKV sources after packing.
    graph = Target(checkpoint.load(rank, "cuda", verify=True), cfg, rank, **options)
    torch.cuda.empty_cache()
    dist.init_process_group(
        "nccl", init_method=uri, rank=rank, world_size=RANKS, timeout=timedelta(minutes=20)
    )
    graphs = []
    try:
        dist.barrier()
        graph.capture()
        graphs.append(graph)
        report = output / f"rank-{rank}.json"
        graph_peak = torch.cuda.max_memory_reserved()
        checks = verify(graph, samples, report)
        save(report, dict(checks=checks))
        stamp = torch.tensor(list(bytes.fromhex(digest(checks))), device="cuda", dtype=torch.uint8)
        first = stamp.clone()
        dist.broadcast(first, src=0)
        if not torch.equal(first, stamp):
            raise ValueError("Target ranks disagree")
        dist.barrier()
        timing = diagnostic(graph, samples)
        save(
            report,
            dict(
                rank=rank,
                options=options,
                diagnostic=timing,
                checks=checks,
                replays=graph.replays,
                allocated=torch.cuda.memory_allocated(),
                capture_peak_reserved=graph_peak,
                peak_reserved=torch.cuda.max_memory_reserved(),
                free=torch.cuda.mem_get_info()[0],
            ),
        )
        dist.barrier()
    finally:
        shutdown(rank, graphs)


def run(args):
    samples = histories(args.history)
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected eight ROCm devices")
    checkpoint = Checkpoint(args.root)
    args.output.mkdir()
    options = dict(shard_gdp=args.shard_gdp, cache_head=args.cache_head, ordered_prefix=args.ordered_prefix)
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "store").as_uri()
        torch.multiprocessing.spawn(worker, (checkpoint, samples, args.output, uri, options), nprocs=RANKS)
    reports = [read(args.output / f"rank-{r}.json") for r in range(RANKS)]
    if any(r["checks"] != reports[0]["checks"] for r in reports):
        raise ValueError("Target ranks disagree")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--history", nargs=2, action="append", required=True)
    cli.add_argument("--shard-gdp", action="store_true")
    cli.add_argument("--cache-head", action="store_true")
    cli.add_argument(
        "--ordered-prefix", action="store_true", help="Order GDP keys and dense W2 before the first MoE"
    )
    run(cli.parse_args())
