"""One-row Flash projections using existing CDNA2 kernels in the pinned CPU reduction order."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

PANEL = 4096


def _panel(x, w):
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    out = torch.empty((1, len(w)), device=x.device, dtype=torch.float32)
    ordered_mv[((len(w) + 7) // 8, 1)](
        x.contiguous().view(torch.uint16),
        w.contiguous().view(torch.uint16),
        out,
        len(w),
        w.shape[1],
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def panels(x, w, project):
    """The AVX2 control restarts eight accumulators every 4096 columns. Round only once."""
    if (
        w.ndim != 2
        or not w.numel()
        or x.shape != (1, w.shape[1])
        or w.shape[1] % 8
        or w.dtype != cpu.BF
        or x.dtype != cpu.BF
        or w.device != x.device
    ):
        raise ValueError("Expected one compatible BF16 row")
    out = None
    for start in range(0, w.shape[1], PANEL):
        cols = slice(start, start + PANEL)
        part = project(x[:, cols], w[:, cols])
        out = part if out is None else out + part
    return out


def _expert(x, pair, repeat, project):
    w, s = pair
    count, n, half = w.shape
    if (
        count != 10
        or n % 16
        or half % 16
        or not n
        or not half
        or repeat not in (1, 10)
        or x.shape != (count // repeat, 2 * half)
        or x.dtype != cpu.BF
        or s.shape != (count, n, half // 16)
        or s.dtype != torch.uint8
        or w.dtype != torch.uint8
        or not all(t.is_cuda and t.is_contiguous() and t.device == x.device for t in (w, s, x))
    ):
        raise ValueError("Invalid compact Flash expert bank")
    ids = torch.arange(count, device=x.device, dtype=torch.int32)
    return project(x, w, s, ids, repeat).to(cpu.BF)


def _four(x, w, s, ids, repeat):
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    count, n, half = w.shape
    out = x.new_empty((count, n))
    _expert_four[(count, n // 16)](
        x, w, s, ids, out, half * 2, n, repeat, 16, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    return out


class Ordered:
    """In assisted mode only small state operations stay on the host. Never read oracle activations."""

    expert_project = staticmethod(_four)

    def __init__(self, assisted):
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise ValueError("Expected one visible ROCm device")
        gpu = torch.cuda.get_device_properties(0)
        if "MI210" not in gpu.name or gpu.gcnArchName.split(":")[0] != "gfx90a":
            raise ValueError("Expected MI210")
        self.device = torch.device("cuda:0")
        self.state = torch.device("cpu") if assisted else self.device
        self.counts = dict(dense=0, gate=0, experts=0, vocabulary=0)

    def transfer(self, tensors):
        # GDP convolutions and normalisations are state operations. Only
        # projection matrices, packed banks and the output head need HBM in both modes.
        result = {}
        for key, tensor in tensors.items():
            dense = (
                tensor.ndim == 2
                and tensor.shape[1] >= 8
                and not key.endswith("norm.weight")
                and key != "tok_embeddings.weight"
            )
            packed = ".experts." in "." + key
            result[key] = tensor.to(self.device if dense or packed else self.state)
        return result

    def linear(self, x, tensors, key):
        if key + ".qscale_weight" in tensors:
            raise ValueError("Unexpected scaled Flash projection")
        self.counts["dense"] += 1
        return panels(x.to(self.device), tensors[key + ".weight"], _panel).to(dtype=cpu.BF, device=self.state)

    def gate(self, x, t, moe):
        self.counts["gate"] += 1
        logits = panels(x.to(self.device), t["gate.weight"], _panel)
        bias = t["router_biases"]
        gains, ids = cpu.route(logits, bias.to(self.device), moe)
        if self.state.type == "cpu":
            # Use the host sigmoid for the small gain vector, never for selecting a different route.
            gains, check = cpu.route(logits.cpu(), bias, moe)
            if not torch.equal(ids.cpu(), check):
                raise ValueError("Host and device Flash gate disagree")
        return gains, ids.to(self.state)

    def expert_slots(self, x, ids, experts, up, down, limit):
        if ids.shape != (1, 10) or ids[0].tolist() != experts or len(set(experts)) != 10:
            raise ValueError("Expected ten compact experts in router order")
        self.counts["experts"] += 1
        h = _expert(cpu.mx_input(x).to(self.device), up, 10, self.expert_project).to(self.state)
        y = getattr(self, "arithmetic", cpu).activate(h, limit, routed=True)
        return (
            _expert(cpu.mx_input(y).to(self.device), down, 1, self.expert_project)
            .to(self.state)
            .reshape(1, 10, -1)
        )

    def logits(self, hidden, weight):
        self.counts["vocabulary"] += 1
        x = hidden.to(self.device)
        return torch.cat([panels(x, block, _panel) for block in weight.split(8192)], dim=1)

    def report(self):
        if not all(self.counts.values()) or self.counts["experts"] != self.counts["gate"]:
            raise ValueError("Incomplete Flash device dispatch")
        return dict(
            device=torch.cuda.get_device_name(0),
            hip=torch.version.hip,
            dispatch=self.counts.copy(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )


def backend(mode):
    if mode == "aligned":
        from vllm_cdna2.models.mistral5_flash.aligned import Aligned

        return Aligned()
    if mode not in ("ordered", "assisted"):
        raise ValueError("Unknown Flash projection mode")
    return Ordered(assisted=mode == "assisted")
