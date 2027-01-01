"""One-MI210 component diagnostics on private, verified Flash histories. No serving path."""

import argparse
import statistics
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5.mistral5_probe import load, sub
from vllm_cdna2.models.mistral5_flash import prefill as p


def reader(streams, t):
    return cpu.wide_read(
        streams, t["attention_connection.reader.read_logit"], t["attention_norm.weight"], 1e-5
    )


def inputs(folder, checksum, layers, expected, cfg, weights, lock, raw):
    """Layer zero post-convolution, layer five attention and teacher-forced MTP routes."""
    path = Path(folder) / "manifest.json"
    tensor = path.with_name("history.safetensors")
    trace = read(path)
    if (
        sha(path) != checksum
        or sha(tensor) != trace["hidden_sha256"]
        or trace["revision"] != lock["revision"]
        or trace["draft"] != digest(lock)
        or sha(Path(layers)) != expected
    ):
        raise ValueError("Unverified Flash prefill inputs")
    with safe_open(layers, framework="pt", device="cpu") as f:
        if f.metadata() != {"manifest": checksum}:
            raise ValueError("Layer reference belongs to another history")
        streams = torch.cat([f.get_tensor(f"{i}.4") for i in range(len(trace["rows"]))])
    hidden = load_file(str(tensor))["hidden"]
    count = len(hidden)
    if not 3 <= count <= p.PAGE or count != len(trace["tokens"]) - 1 or count != len(streams):
        raise ValueError("Expected one bounded Flash history")
    zero, five = (sub(raw, f"layers.{i}.") for i in (0, 5))
    a = sub(zero, "attention.")
    embed = weights["tok_embeddings.weight"][trace["tokens"][:-1]]
    x = reader(embed[:, None].expand(-1, 3, -1), zero)
    conv = torch.cat([a[k + "_conv1d.weight"] for k in "qkv"]).float()
    projected = torch.cat([cpu.linear(x, a, "w" + k) for k in "qkv"], 1)
    windows = torch.nn.functional.pad(projected, (0, 0, 3, 0)).unfold(0, 4, 1)
    values = torch.nn.functional.silu((windows.float() * conv).sum(-1)).bfloat16()
    q, k, v = values.split((5120, 15360, 7680), -1)
    decay = cpu.decay_logits(
        a["decay.A_log"], cpu.linear(x, a, "w_decay"), a["decay.dt_bias"], cfg["gdp"]["decay"]["lower_bound"]
    )
    y = reader(streams, five)
    index = cpu.linear(y, five, "attention.indexer.wk")
    norm = sub(five, "attention.indexer.k_norm.")
    key = torch.nn.functional.layer_norm(
        index.float(), (128,), norm["weight"].float(), norm["bias"].float(), 1e-6
    )
    routes, latent, cache = [], [], None
    for i, token in enumerate(trace["tokens"][1:]):
        cache, _, _, shortcut, _, ids = draft.prepare(token, hidden[i : i + 1], cache, weights, cfg)
        latent.append(cpu.linear(shortcut, weights, "mtp_layers.0.routed_expert_down_proj"))
        routes.append(ids)
    return dict(
        q=q.view(count, 40, 128)[:, :5],
        k=k.view(count, 40, 3, 128)[:, :5],
        v=v.view(count, 40, 3, 64)[:, :5],
        beta=cpu.linear(x, a, "w_beta").float().view(count, 40, 3).sigmoid()[:, :5],
        decay=decay[:, :5],
        query=cpu.linear(y, five, "attention.wq").view(count, 32, 256),
        kv=torch.cat([cpu.linear(y, five, "attention." + k) for k in ("wk", "wv")], 1),
        key=key.bfloat16(),
        ids=torch.cat(routes).int(),
        latent=torch.cat(latent),
    )


def bucket(rows, start, count):
    if start < 0 or not 1 <= count <= p.BUCKET or start + count > len(rows["ids"]):
        raise ValueError("Invalid Flash prefill slice")
    result = {}
    for key, t in rows.items():
        out = t.new_full((p.BUCKET, *t.shape[1:]), -1 if key == "ids" else 7)
        out[:count] = t[start : start + count]
        result[key] = out
    p.validate(result, torch.device("cpu"))
    return result


def error(label, actual, expected):
    actual = actual.cpu()
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"{label} layout mismatch")
    delta = (actual.float() - expected.float()).flatten(1).norm(dim=1)
    relative = float((delta / expected.float().flatten(1).norm(dim=1).clamp_min(1e-12)).max())
    if not relative <= 0.01:
        raise ValueError(f"{label} relative L2 {relative}")
    return relative


def schedule(samples):
    """Keep the original two histories. Optionally cancel and reuse a busy slot."""
    if len(samples) not in (2, 3) or any(not 3 <= len(s["ids"]) <= p.PAGE for s in samples):
        raise ValueError("Expected two or three bounded Flash histories")

    def prefill(slot, index, *, split=False):
        # Reserve the last row for the first decode after all prefill chunks.
        end = len(samples[index]["ids"]) - 1
        if split:
            yield slot, index, 0, 1
        for start in range(int(split), end, p.BUCKET):
            yield slot, index, start, min(end - start, p.BUCKET)

    def decode(slot, index):
        return slot, index, len(samples[index]["ids"]) - 1, 1

    yield from prefill(0, 0)
    yield decode(0, 0)
    yield from prefill(1, 1, split=True)
    yield decode(1, 1)
    if len(samples) == 3:
        # Keep slot one live across cancellation and every replacement chunk.
        yield from prefill(1, 1)
        yield from prefill(0, 0)
        yield from prefill(0, 2, split=True)
        yield decode(1, 1)
        yield decode(0, 2)


def checked_chunks(graph, samples):
    control = p.State("cpu")
    for slot, index, start, size in schedule(samples):
        other = graph.memory[1 - slot].clone()
        if start == 0:
            control.reset(slot)
            graph.reset(slot)
            if graph.memory[slot].any() or graph.pages.cache[slot].any():
                raise ValueError("Stale Flash state after reset")
        if graph.lengths != control.lengths or graph.lengths[slot] != start:
            raise ValueError("Changed Flash prefill position")
        data = bucket(samples[index], start, size)
        expected = control.append(slot, size, data)
        y, attn, groups = graph.append(slot, size, {k: v.to(graph.memory.device) for k, v in data.items()})
        if any(not torch.equal(a.cpu(), b) for a, b in zip(groups, expected[2], strict=True)):
            raise ValueError("Changed Flash expert grouping")
        if not torch.equal(other, graph.memory[1 - slot]):
            raise ValueError("Changed inactive Flash memory")
        if not torch.equal(graph.pages.cache.cpu(), control.pages.cache):
            raise ValueError("Changed Flash FP8 page")
        if graph.lengths != control.lengths:
            raise ValueError("Changed Flash committed length")
        yield (
            data,
            dict(
                slot=slot,
                history=index,
                start=start,
                count=size,
                gdp=error("GDP", y, expected[0]),
                attention=error("attention", attn, expected[1]),
                state=error("state", graph.memory, control.memory),
            ),
        )


def verify(graph, samples, weights):
    if not graph.memory.is_cuda:
        raise ValueError("Expected device-resident Flash state")
    reports = []
    for data, report in checked_chunks(graph, samples):
        size = report["count"]
        prepared = cpu.mx_input(data["latent"])
        if not torch.equal(graph.prepared.cpu(), prepared):
            raise ValueError("Changed expert operands")
        ref = torch.zeros_like(graph.projected, device="cpu")
        for j, e in enumerate(data["ids"][:size].flatten().tolist()):
            key = f"mtp_layers.0.experts.{e}.w1.weight"
            w = fast._decode_pairs(weights[key][: p.WIDTH], weights[key + "_scale"][: p.WIDTH])
            ref[j] = (w.float() @ prepared[j // p.SLOTS].float()).bfloat16()
        reports.append(dict(report, w1=error("W1", graph.projected, ref)))
    return reports


def private_pools(graphs):
    """Count resident allocator segments once per independent capture after replay."""
    pools = {name: graph.pool() for name, graph in graphs.items()}
    if (0, 0) in pools.values() or len(set(pools.values())) != len(pools):
        raise ValueError("Expected distinct private Flash graph pools")
    result = {}
    for name, pool in pools.items():
        segments = torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False)
        result[name] = dict(
            reserved_bytes=sum(s["total_size"] for s in segments),
            allocated_bytes=sum(s["allocated_size"] for s in segments),
        )
    return result


def timings(graph, sample):
    """Time one checked prefill chunk, restoring state outside every event pair."""
    count = min(p.BUCKET, len(sample["ids"]) - 1)
    graph.reset(0)
    graph.append(0, count, {k: v.cuda() for k, v in bucket(sample, 0, count).items()})
    target = graph.memory[0].clone()
    results = []
    components = [*graph.graphs, "chunk"]
    for names in (components, reversed(components)):
        order = []
        for name in names:
            times = []
            for _ in range(20):
                if name in ("gdp", "chunk"):
                    graph.memory[0].zero_()
                if name in ("attention", "chunk"):
                    graph.pages.cache[0].zero_()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                if name == "chunk":
                    for component in graph.graphs.values():
                        component.replay()
                else:
                    graph.graphs[name].replay()
                end.record()
                end.synchronize()
                times.append(1000 * begin.elapsed_time(end))
            if not torch.equal(target, graph.memory[0]):
                raise ValueError("Non-reproducible Flash recurrent state")
            order.append(
                dict(component=name, median_us=statistics.median(times), min_us=min(times), max_us=max(times))
            )
        results.append(order)
    return dict(count=count, orders=results)


@torch.inference_mode()
def run(root, histories):
    if not torch.version.hip or torch.cuda.device_count() != 1 or "MI210" not in torch.cuda.get_device_name():
        raise ValueError("Expected one MI210")
    if len(histories) not in (2, 3) or len({h[1] for h in histories}) != len(histories):
        raise ValueError("Expected two distinct histories and an optional third for slot reuse")
    cfg, w, lock = store.load(root, "flash")
    raw = load(root, model.fixture("flash")[1])
    samples = [inputs(*args, cfg, w, lock, raw) for args in histories]
    torch.cuda.reset_peak_memory_stats()
    graph = p.BucketGraphs(bucket(samples[0], 0, 1), w, 0)
    reports = verify(graph, samples, w)
    if graph.replays != len(reports):
        raise ValueError("Missing Flash graph replay")
    diagnostic = timings(graph, samples[0])
    return dict(
        revision=lock["revision"],
        histories=[h[1] for h in histories],
        torch=str(torch.__version__),
        hip=torch.version.hip,
        device=torch.cuda.get_device_name(),
        checks=reports,
        diagnostic=diagnostic,
        private_pools=private_pools(graph.graphs),
        retained_bytes=graph.pool_bytes,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        serving=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--history",
        action="append",
        nargs=4,
        required=True,
        metavar=("FOLDER", "SHA", "LAYERS", "LAYER_SHA"),
        help="Repeat twice, or add a third held-out history for cancellation and slot reuse",
    )
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output")
    save(args.output, run(args.root, args.history))
