"""One resident Flash TP8 routed bank. W2 outputs are partials before rank reduction."""

import torch

from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_fast as fast

LATENT = 1536
WIDTH = 896
EXPERTS = 512
SLOTS = 10
RANKS = 8


def fp32(x, w):
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    n, k = w.shape
    params = model.schedule(n, k, "bf16", 1)
    out = x.new_empty((1, n), dtype=torch.float32)
    launch.ops.gemv[(1, n // params["BN"])](x, w, x, x, out, FP32_PARTIAL=True, **params, **launch.OPTIONS)
    return out


def rank_pair(raw, scales, rank, part):
    """Select whole W1 rows or matching W2 groups before stacking the expert bank."""
    if type(rank) is not int or rank not in range(RANKS) or part not in (1, 2):
        raise ValueError("Invalid TP8 rank or projection")
    n, k = (WIDTH * RANKS, LATENT) if part == 1 else (LATENT, WIDTH * RANKS)
    if (
        raw.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or raw.shape != (n, k // 2)
        or scales.shape != (n, k // 32)
        or raw.device.type != "cpu"
        or scales.device.type != "cpu"
    ):
        raise ValueError("Expected publisher Flash expert codes and scales")
    dim = part - 1
    w, s = (t.narrow(dim, rank * (t.size(dim) // RANKS), t.size(dim) // RANKS) for t in (raw, scales))
    if (s == 255).any():
        raise ValueError("Reserved MXFP4 scale")
    return w, s


def bank(weights, prefix, rank, part, device):
    pairs = []
    for expert in range(EXPERTS):
        key = f"{prefix}experts.{expert}.w{part}.weight"
        pairs.append(rank_pair(weights[key], weights[key + "_scale"], rank, part))
    return tuple(torch.stack(items).to(device) for items in zip(*pairs, strict=True))


def partial(x, pair, ids, out, repeat):
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch

    n = out.size(1)
    params = model.schedule(n, x.size(1), "packed", 1, experts=EXPERTS, repeat=repeat)
    launch.ops.gemv[(SLOTS, n // params["BN"])](
        x, *pair, ids, out, FP32_PARTIAL=True, **params, **launch.OPTIONS
    )


class ExpertGraph:
    """Single-stream decode. The router writes ten global IDs into ids before replay."""

    def __init__(self, weights, prefix, rank):
        self.up = bank(weights, prefix, rank, 1, "cuda")
        self.down = bank(weights, prefix, rank, 2, "cuda")
        self.table = fast.activation_table(routed=True).cuda()
        self.x = torch.zeros((1, LATENT), device="cuda", dtype=torch.bfloat16)
        self.ids = torch.arange(SLOTS, device="cuda", dtype=torch.int32).view(1, SLOTS)
        self.prepared = torch.empty_like(self.x)
        self.w1 = torch.empty((SLOTS, WIDTH), device="cuda", dtype=torch.float32)
        self.rounded = torch.empty_like(self.w1, dtype=torch.bfloat16)
        self.hidden = torch.empty_like(self.rounded)
        self.w2 = torch.empty((SLOTS, LATENT), device="cuda", dtype=torch.float32)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._run()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._run()
        torch.cuda.current_stream().wait_stream(stream)

    def _run(self):
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        launch.prepare(self.x, self.table, self.prepared)
        partial(self.prepared, self.up, self.ids, self.w1, SLOTS)
        self.rounded.copy_(self.w1)
        launch.prepare(self.rounded, self.table, self.hidden, activate=True)
        partial(self.hidden, self.down, self.ids, self.w2, 1)

    def replay(self):
        self.graph.replay()
        return self.w2
