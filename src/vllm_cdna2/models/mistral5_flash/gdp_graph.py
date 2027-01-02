"""One resident Flash GDP layer. Diagnostic single-token graph with two independent slots."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_store as store
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5.mistral5_probe import sub
from vllm_cdna2.models.mistral5_flash.check_expert_graph import diagnostic
from vllm_cdna2.models.mistral5_flash.rank_graphs import DIM, drift
from vllm_cdna2.models.mistral5_nano import ordered_fp32

HEADS = 40
PARTS = (5120, 15360, 7680)
CHANNELS = sum(PARTS)


def validate(cfg):
    g = cfg["gdp"]
    if (
        cfg["dim"] != DIM
        or cfg["norm_eps"] != 1e-5
        or cfg["hybrid_layer_pattern"][:2] != "M-"
        or g["n_v_heads"] != HEADS
        or g["n_qk_heads"] != HEADS
        or g["qk_head_dim"] != 128
        or g["v_head_dim"] != 64
        or g["num_householder"] != 3
        or g["conv_kernel_size"] != 4
        or g["decay"]["lower_bound"] != -20.0
    ):
        raise ValueError("Unsupported Flash layer zero")


def load_layer(folder):
    config, lock = model.fixture("flash")
    validate(config["config"])
    name = model.shard(1, len(lock["shards"]))
    path = folder / name
    meta = lock["shards"][name]
    if path.stat().st_size != meta["size"] or sha(path) != meta["sha256"]:
        raise ValueError("Unverified first shard")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        layer = {k.removeprefix("layers.0."): f.get_tensor(k) for k in f.keys() if k.startswith("layers.0.")}
    if len(layer) != 17 or any(t.dtype != cpu.BF for t in layer.values()):
        raise ValueError("Incomplete layer zero")
    return config["config"], layer


def linear(x, weight):
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    y = x.new_empty((1, len(weight)))
    launch.project(x, weight, x, x, y, "bf16")
    return y


def ordered_partial(x, weight):
    """Keep eight FP32 lanes and defer rounding until after the panel or rank sum."""
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    n, k = weight.shape
    if (
        x.shape != (1, k)
        or k % 8
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.dtype != cpu.BF
        or weight.dtype != cpu.BF
        or x.device != weight.device
    ):
        raise ValueError("Expected one contiguous BF16 projection")
    out = x.new_empty((1, n), dtype=torch.float32)
    ordered_mv[((n + 7) // 8, 1)](
        x.view(torch.uint16),
        weight.view(torch.uint16),
        out,
        n,
        k,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


class OrderedKeys:
    """Pack key panels once. Queries and values keep their original GEMV."""

    def __init__(self, q, k, v):
        if k.shape[1] != DIM:
            raise ValueError("Expected full Flash input width")
        self.q, self.v = q, v
        self.left, self.right = (part.contiguous() for part in k.split(4096, dim=1))

    def __call__(self, x):
        a, b = x.split(4096, dim=1)
        key = ordered_partial(a, self.left) + ordered_partial(b, self.right)
        return torch.cat((linear(x, self.q), key.bfloat16(), linear(x, self.v)), dim=1)


class LayerZero:
    heads = HEADS
    parts = PARTS
    readout = staticmethod(linear)

    def __init__(self, t, cfg, *, fused, capture=True, ordered_keys=False):
        validate(cfg)
        self.fused = fused
        self.factors = t["attention_connection.reader.read_logit"].cpu().float().sigmoid().bfloat16().cuda()
        self.norm = t["attention_norm.weight"].cuda()
        self.coeffs = ordered_fp32.coefficients(
            t["attention_connection.writer.write_logit"].cpu(),
            t["attention_connection.writer.discount.retention_logit"].cpu(),
            cfg["residual"]["wide_residual"]["retention"]["max_forget"],
        ).cuda()
        a = sub(t, "attention.")
        weights = [a["w" + p + ".weight"] for p in "qkv"]
        if ordered_keys:
            self.qkv = OrderedKeys(*(w.cuda() for w in weights))
        else:
            self.qkv = torch.cat(weights).cuda()
        self.kernel = torch.cat([a[p + "_conv1d.weight"] for p in "qkv"]).cuda()
        self.weights = {
            k: v.cuda()
            for k, v in a.items()
            if k not in {p + "_conv1d.weight" for p in "qkv"}
            and k not in {"w" + p + ".weight" for p in "qkv"}
        }
        self.table = F.silu(torch.arange(65536, dtype=torch.int32).short().view(cpu.BF).float()).cuda()
        self.streams = torch.zeros((1, 3, DIM), device="cuda", dtype=cpu.BF)
        self.src = torch.zeros(1, device="cuda", dtype=torch.int64)
        self.dst = torch.zeros_like(self.src)
        self.conv = torch.zeros((2, 3, sum(self.parts)), device="cuda", dtype=cpu.BF)
        self.state = torch.zeros((2, self.heads, 64, 128), device="cuda", dtype=torch.float32)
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
            self.output = self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.clear()

    def clear(self):
        self.conv.zero_()
        self.state.zero_()

    def step(self):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch
        from vllm_cdna2.models.mistral5_nano import ordered_fusion as fusion

        t = self.weights
        read = (self.streams.float() * self.factors.float()[:, None]).sum(1).bfloat16()
        x = cpu.rms(read, self.norm)
        qkv = self.qkv(x) if isinstance(self.qkv, OrderedKeys) else linear(x, self.qkv)
        window = torch.cat((self.conv.index_select(0, self.src)[0], qkv))
        if self.fused:
            mixed = fusion.conv_silu(window, self.kernel, flash=True)
        else:
            mixed = F.silu((window.float().T * self.kernel.float()).sum(-1)).bfloat16()[None]
        q, k, v = mixed.split(self.parts, -1)
        beta = linear(x, t["w_beta.weight"])[:, : 3 * self.heads].float().sigmoid().view(1, self.heads, 3)
        decay = cpu.decay_logits(
            t["decay.A_log"], linear(x, t["w_decay.weight"])[:, : self.heads], t["decay.dt_bias"], -20.0
        )
        state = self.state.index_select(0, self.src)
        new = torch.empty_like(state)
        out = x.new_empty((1, self.heads, 64))
        launch.recurrent(
            q.view(1, self.heads, 128),
            k.view(1, self.heads, 3, 128),
            v.view(1, self.heads, 3, 64),
            beta,
            decay,
            state[0],
            new,
            out,
        )
        self.conv.index_copy_(0, self.dst, window[None, 1:])
        self.state.index_copy_(0, self.dst, new)
        gate = linear(x, t["wo_gate.weight"])
        weight = t["o_norm.weight"].view(self.heads, 64)
        if self.fused:
            y = fusion.gated_rms(out, gate, self.table, weight, flash=True)
        else:
            y = cpu.rms(out.float() * F.silu(gate.float()).view_as(out), weight)
        update = self.readout(y.flatten(1), t["wo.weight"])
        return ordered_fp32.write(self.streams, update, self.coeffs)

    def apply(self, row, slot):
        self.src.fill_(slot)
        self.dst.fill_(slot)
        self.streams.copy_(row)
        other = [t[1 - slot].clone() for t in (self.conv, self.state)]
        self.output.fill_(float("nan"))
        self.graph.replay()
        if not all(
            torch.equal(t[1 - slot], expected)
            for t, expected in zip((self.conv, self.state), other, strict=True)
        ):
            raise ValueError("Other slot changed")
        return self.output.cpu(), self.conv[slot].cpu(), self.state[slot].cpu()


def references(histories, root, t, cfg):
    _, weights, lock = store.load(root, "flash")
    result = []
    for folder, expected in histories:
        path = Path(folder) / "manifest.json"
        trace = read(path)
        if sha(path) != expected or trace["revision"] != lock["revision"] or trace["draft"] != digest(lock):
            raise ValueError("Changed Flash token history")
        state = None
        samples = []
        for token in trace["tokens"][:-1]:
            x = weights["tok_embeddings.weight"][token].view(1, 1, DIM).repeat(1, 3, 1)
            y, state = target.block(x, t, cfg, "M", False, state)
            samples.append((x, (y, state.conv, state.memory)))
        result.append(samples)
    if len(result) != 2 or min(map(len, result)) < 2:
        raise ValueError("Expected two histories")
    return result


def compare(actual, expected):
    errors = [drift(a, b) for a, b in zip(actual, expected, strict=True)]
    if any(error["max_relative_l2"] > 0.01 for error in errors):
        raise ValueError(f"GDP drift {errors}")
    return dict(zip(("streams", "conv", "state"), errors, strict=True))


def verify(graph, samples, *, saved=None):
    graph.clear()
    if saved is None:
        saved = {}
    errors = []
    for pos in range(max(map(len, samples))):
        for slot, rows in enumerate(samples):
            if pos < len(rows):
                x, expected = rows[pos]
                actual = graph.apply(x, slot)
                errors.append(dict(slot=slot, position=pos, **compare(actual, expected)))
                saved[slot, pos] = actual
    graph.clear()
    for slot in (1, 0):
        for pos, (x, _) in enumerate(samples[slot]):
            again = graph.apply(x, slot)
            if any(not torch.equal(a, b) for a, b in zip(again, saved[slot, pos], strict=True)):
                raise ValueError("GDP replay changed after reset")
    return errors


def worker(rank, checkpoint, samples, output):
    torch.cuda.set_device(rank)
    if "MI250" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected MI250")
    cfg, t = load_layer(checkpoint)
    path = output / f"rank-{rank}.json"
    graphs = [LayerZero(t, cfg, fused=fused) for fused in (False, True)]
    evidence = dict(
        checks=[verify(g, samples) for g in graphs],
        diagnostic=[],
        device=torch.cuda.get_device_name(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    save(path, evidence)
    for i in (0, 1, 1, 0) if rank % 2 == 0 else (1, 0, 0, 1):
        graph = graphs[i]
        # Hold the incoming state fixed by writing the repeated update to the other slot.
        graph.src.fill_(0)
        graph.dst.fill_(1)
        graph.streams.copy_(samples[1][0][0])
        evidence["diagnostic"].append(dict(fused=bool(i), **diagnostic(graph.graph)))
    save(path, evidence)
    print(rank, evidence["diagnostic"], flush=True)


def run(args):
    if not torch.version.hip or torch.cuda.device_count() != 8:
        raise RuntimeError("Expected eight MI250 GCDs")
    args.output.mkdir()
    cfg, t = load_layer(args.checkpoint)
    samples = references(args.history, args.root, t, cfg)
    # Layer zero is replicated. Each GCD independently checks and times a full layer.
    torch.multiprocessing.spawn(worker, (args.checkpoint, samples, args.output), nprocs=8)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--history", nargs=2, action="append", required=True)
    return cli.parse_args()


if __name__ == "__main__":
    run(arguments())
