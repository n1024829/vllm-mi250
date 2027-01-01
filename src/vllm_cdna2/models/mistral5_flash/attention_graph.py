"""Flash layer-five short-history attention. One query and two independent FP8 pages."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5.mistral5_probe import sub
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, RANKS, drift
from vllm_cdna2.models.mistral5_nano import ordered_fp32, sparse

PAGE = 16
KEY = "attention_connection"


def inputs(args):
    cfg, weights, lock = store.load(args.root, "flash")
    dsa = cfg["dsa"]
    if (
        cfg["hybrid_layer_pattern"][:7] != "M-M-M*E"
        or cfg["n_heads"] != 32
        or cfg["head_dim"] != 256
        or not dsa["fp8_kv_cache"]
        or dsa["topk"] < PAGE
        or dsa["norm_eps"] != 1e-6
        or cfg["norm_eps"] != 1e-5
    ):
        raise ValueError("Unexpected Flash attention layout")
    _, target_lock = model.fixture("flash")
    if target_lock["revision"] != lock["revision"]:
        raise ValueError("Checkpoint mismatch")
    raw = {}
    for number in (1, 2, 3, 5, 6):
        name = model.shard(number, len(target_lock["shards"]))
        path = args.checkpoint / name
        if sha(path) != target_lock["shards"][name]["sha256"]:
            raise ValueError(f"Unverified shard {number}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(tuple(f"layers.{i}." for i in range(5))) or k.startswith(
                    "layers.5.attention"
                ):
                    raw[k] = f.get_tensor(k)
    t = sub(raw, "layers.5.")
    earlier = [fast.prepare(sub(raw, f"layers.{i}.")) for i in range(5)]
    samples = []
    for folder, checksum in args.history:
        path = Path(folder) / "manifest.json"
        trace = read(path)
        if sha(path) != checksum or trace["revision"] != lock["revision"] or trace["draft"] != digest(lock):
            raise ValueError("Changed Flash input history")
        states = [None] * 5
        rows = []
        cache = []
        for token in trace["tokens"][:-1]:
            streams = weights["tok_embeddings.weight"][token].view(1, 1, DIM).repeat(1, 3, 1)
            for i, layer in enumerate(earlier):
                streams, states[i] = target.block(
                    streams, layer, cfg, cfg["hybrid_layer_pattern"][i], False, states[i]
                )
            rows.append((streams, reference(streams, t, cfg, cache)))
        samples.append(rows)
    if len(samples) != 2 or not all(2 <= len(rows) <= PAGE for rows in samples):
        raise ValueError("Expected two bounded histories")
    # Detach the small layer payload from the full mapped shards before spawning.
    return (
        {k: v.clone() for k, v in t.items()},
        samples,
        cfg["residual"]["wide_residual"]["retention"]["max_forget"],
    )


def reference(streams, t, cfg, cache):
    x = cpu.wide_read(streams, t[KEY + ".reader.read_logit"], t["attention_norm.weight"], cfg["norm_eps"])
    q = cpu.linear(x, t, "attention.wq").view(32, 256)
    kv = torch.cat([cpu.linear(x, t, "attention." + p) for p in ("wk", "wv")], -1)
    key = norm(cpu.linear(x, t, "attention.indexer.wk"), t)
    cache.append(cpu.fp8_rows(kv))
    y = cpu.sparse_mqa(q, torch.cat(cache), torch.arange(len(cache)), len(cache))
    update = cpu.linear(y.reshape(1, -1), t, "attention.wo")
    out = cpu.wide_write(streams, update, t, KEY, cfg["residual"]["wide_residual"]["retention"]["max_forget"])
    return q, kv, key, y, out


def norm(y, t):
    p = "attention.indexer.k_norm."
    return F.layer_norm(y.float(), (128,), t[p + "weight"].float(), t[p + "bias"].float(), 1e-6).bfloat16()


class Attention:
    heads = 32

    def __init__(self, t, limit, *, capture=True):
        self.t = {k: v.cuda() for k, v in t.items()}
        self.factors = t[KEY + ".reader.read_logit"].cpu().float().sigmoid().bfloat16().cuda()
        self.gains = ordered_fp32.coefficients(
            t[KEY + ".writer.write_logit"].cpu(), t[KEY + ".writer.discount.retention_logit"].cpu(), limit
        ).cuda()
        self.streams = torch.zeros((1, 3, DIM), device="cuda", dtype=cpu.BF)
        self.pages = sparse.Paged(
            torch.zeros((2, PAGE, sparse.page_bytes(False)), dtype=torch.uint8, device="cuda"), False
        )
        self.batch = sparse.Batch(
            torch.arange(2, dtype=torch.int32, device="cuda")[:, None],
            torch.zeros(1, dtype=torch.int64, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.ones(1, dtype=torch.int32, device="cuda"),
            PAGE,
        )
        self.ids = torch.arange(PAGE, dtype=torch.int32, device="cuda")
        if not capture:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self.step()
        torch.cuda.current_stream().wait_stream(stream)

    def readout(self, x):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        w = self.t["attention.wo.weight"]
        out = x.new_empty((1, len(w)))
        launch.project(x, w, x, x, out, "bf16")
        return out

    def step(self):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch
        from vllm_cdna2.models.mistral5_nano.ops import attend

        def project(x, key):
            w = self.t["attention." + key + ".weight"]
            out = x.new_empty((1, len(w)))
            launch.project(x, w, x, x, out, "bf16")
            return out

        read = (self.streams.float() * self.factors.float()[:, None]).sum(1).bfloat16()
        x = cpu.rms(read, self.t["attention_norm.weight"])
        q = project(x, "wq").view(self.heads, 256)
        kv = torch.cat([project(x, p) for p in ("wk", "wv")], -1)
        key = norm(project(x, "indexer.wk"), self.t)
        m = self.batch
        self.pages.write(m, key, kv)
        # One query only. The Nano row stride is unused at query index zero.
        y = torch.empty_like(q)
        for group, dest in zip(q.split(16), y.split(16), strict=True):
            attend[(1, len(group))](
                self.pages.cache,
                group,
                m.table,
                m.requests,
                m.ends,
                self.ids,
                dest,
                self.pages.cache.stride(0),
                m.table.stride(0),
                P=PAGE,
                DRAFT=False,
                TOP=PAGE,
                B=8,
                **launch.OPTIONS,
            )
        out = ordered_fp32.write(self.streams, self.readout(y.view(1, -1)), self.gains)
        return q, kv, key, y, out

    def apply(self, x, slot, pos):
        if slot not in range(2) or pos not in range(PAGE):
            raise ValueError("Invalid attention slot")
        self.streams.copy_(x)
        self.batch.slots.fill_(slot * PAGE + pos)
        self.batch.requests.fill_(slot)
        self.batch.ends.fill_(pos + 1)
        self.graph.replay()
        return [v.cpu() for v in self.outputs]


def write_expected(cache, slot, pos, key, kv):
    index = cpu.fp8_rows(key)[0]
    cache.keys[slot, pos].copy_(index[:128])
    cache.scales[slot, pos].copy_(index[128:].view(torch.float32)[0])
    cache.kv[slot, pos].copy_(cpu.fp8_rows(kv)[0])


def verify(graph, samples, *, saved=None):
    checks = []
    if saved is None:
        saved = {}
    for order in ((0, 1), (1, 0)):
        graph.pages.cache.zero_()
        expected = sparse.Paged(torch.zeros_like(graph.pages.cache, device="cpu"), False)
        for pos in range(max(map(len, samples))):
            for slot in order:
                if pos >= len(samples[slot]):
                    continue
                x, reference = samples[slot][pos]
                actual = graph.apply(x, slot, pos)
                write_expected(expected, slot, pos, actual[2], actual[1])
                if not torch.equal(graph.pages.cache.cpu(), expected.cache):
                    raise ValueError(f"Incorrect FP8 encoding or cross-slot write at {slot}/{pos}")
                if (slot, pos) in saved:
                    if not all(torch.equal(a, b) for a, b in zip(actual, saved[slot, pos], strict=True)):
                        raise ValueError("Replay after reset changed")
                    continue
                saved[slot, pos] = actual
                errors = [drift(a, b) for a, b in zip(actual, reference, strict=True)]
                if any(e["max_relative_l2"] > 0.01 for e in errors):
                    raise ValueError(f"Attention drift at {slot}/{pos} {errors}")
                checks.append(dict(slot=slot, pos=pos, errors=errors))
    return checks


def worker(rank, weights, samples, limit, output):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    graph = Attention(weights, limit)
    checks = verify(graph, samples)
    save(
        output / f"rank-{rank}.json",
        dict(
            rank=rank,
            checks=checks,
            diagnostic=diagnostic(graph.graph),
            reserved=torch.cuda.max_memory_reserved(),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--history", nargs=2, action="append", required=True)
    args = cli.parse_args()
    args.output.mkdir()
    if not torch.version.hip or torch.cuda.device_count() != RANKS:
        raise RuntimeError("Expected all eight MI250 GCDs")
    torch.multiprocessing.spawn(worker, (*inputs(args), args.output), nprocs=RANKS)
