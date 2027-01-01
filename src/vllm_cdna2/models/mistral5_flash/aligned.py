"""Opt-in Flash single-row arithmetic for the pinned AVX2 reference.

Uniform BF16 tables are prepared from the checkpoint and scalar functions.
They never depend on the prompt, captured activations or selected experts.
"""

import torch
from torch.nn import functional as F

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5_flash import MAX_ALIGNED_POSITIONS, expert_panel
from vllm_cdna2.models.mistral5_flash.ordered import Ordered
from vllm_cdna2.models.mistral5_nano import ordered_fp32, ordered_sigmoid


def index(x):
    if x.dtype != cpu.BF:
        raise ValueError("Expected BF16 lookup input")
    return x.contiguous().view(torch.int16).int() & 65535


def route(logits, bias, moe):
    """Bias FP32 logits only for ranking. Normalize the original sigmoid scores."""
    if (
        logits.shape != (1, 512)
        or logits.dtype != torch.float32
        or bias.shape != (512,)
        or moe["router_bias_space"] != "logit"
        or moe["num_experts_per_tok"] != 10
        or moe["num_experts"] != 512
        or not torch.isfinite(logits).all()
        or not torch.isfinite(bias).all()
    ):
        raise ValueError("Expected one finite Flash gate")
    keys = logits + bias.float()
    if not torch.isfinite(keys).all():
        raise ValueError("Nonfinite Flash routing keys")
    ids = keys.argsort(dim=-1, descending=True, stable=True)[:, :10]
    scores = ordered_sigmoid.sigmoid(logits).gather(1, ids)
    terms = scores.unbind(1)
    # The AVX2 sum first combines the two scalar tail entries.
    total = sum(terms[:8], terms[8] + terms[9])
    gains = (scores.double() / total[:, None].double()).float() * moe["routed_scale"]
    if not torch.isfinite(gains).all():
        raise ValueError("Degenerate Flash gate")
    return gains, ids.int()


def _scores(q, k, width):
    products = q.float()[:, None, :] * k.float()[None, :, :]
    lanes = sum(products.view(32, len(k), 256 // width, width).unbind(2))
    while lanes.size(-1) > 1:
        lanes = lanes[..., ::2] + lanes[..., 1::2]
    return lanes.squeeze(-1)


def draft_width():
    """Identify the live host BLAS reduction without using model inputs or predictions."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    q = torch.randn(32, 256, device="cpu", generator=gen).bfloat16().float()
    rows = torch.randn(3, 512, device="cpu", generator=gen).bfloat16().float()
    # The first position has unit softmax weight regardless of the dot product.
    for width in (16, 1):
        if all(torch.equal(_scores(q, k, width), q @ k.T) for k in (rows[:2, :256], rows[:, :256])):
            return width
    raise ValueError("Unrecognized Flash draft host attention reduction")


def short_attention(q, k, v, *, width=16):
    """The frozen target uses 16 lanes. A live draft may use a serial dot."""
    if (
        q.shape != (32, 256)
        or not 1 <= len(k) <= MAX_ALIGNED_POSITIONS
        or k.shape != (len(k), 256)
        or k.shape != v.shape
    ):
        raise ValueError("Expected one to ten chronological Flash rows")
    if width not in (1, 16) or (width == 1 and len(k) > 3):
        raise ValueError("Unexpected Flash attention reduction")
    # The shared AVX2 softmax reduces eight lanes at a time.
    padded = ((len(k) + 7) // 8) * 8
    score = F.pad(_scores(q, k, width) / 16, (0, padded - len(k)))
    live = torch.arange(padded, device=q.device) < len(k)
    prob = ordered_sigmoid.vector_softmax(score[None], live[None])[0, :, : len(k)]
    out = torch.zeros_like(q, dtype=torch.float32)
    for i in range(len(k)):
        # Emulate the single FP32 rounding of an FMA on both backends.
        out = (out.double() + prob[:, i, None].double() * v[i].double()).float()
    return out.to(cpu.BF)


def decay_table(a, bias, grid):
    """Keep 40-element rows separate so the scalar SIMD tail stays in place."""
    if a.shape != (40,) or bias.shape != (40,) or grid.shape != (65536,):
        raise ValueError("Expected 40 decay heads and the complete BF16 grid")
    x = grid[:, None] + bias.float()
    work = x.new_empty((len(grid), 41))[:, :40]
    torch.ops.aten.softplus.out(x, 1, 20, out=work)
    logs = (-a.float().exp() * work).clamp_min(-20)
    torch.exp(logs, out=work)
    return work.contiguous()


class Arithmetic:
    def __init__(self, device):
        self.device = device
        self.attention_width = 16
        self.grid = torch.arange(65536, dtype=torch.int32, device="cpu").short().view(cpu.BF).float()
        self.tables = {r: fast.activation_table(routed=r).to(device) for r in (False, True)}
        self.silu = F.silu(self.grid).to(device)
        beta = self.grid.new_empty((65536, 121))[:, :120]
        torch.sigmoid(self.grid[:, None].expand(-1, 120).contiguous(), out=beta)
        self.beta = beta.contiguous().to(device)
        self.used = dict(rms=0, attention=0, gdp=0, activation=0, mix=0)

    def constants(self, source, dest):
        for name, value in source.items():
            if name.endswith(".writer.write_logit"):
                prefix = name.removesuffix(".writer.write_logit")
                dest[prefix + ".gains"] = ordered_fp32.coefficients(
                    value, source[prefix + ".writer.discount.retention_logit"]
                ).to(self.device)
            elif name == "attention.decay.A_log":
                dest["attention.factors"] = decay_table(
                    value, source["attention.decay.dt_bias"], self.grid
                ).to(self.device)

    def rms(self, x, weight, eps):
        self.used["rms"] += 1
        if x.is_cuda:
            from vllm_cdna2.models.mistral5_nano import ordered_device

            return ordered_device.rms(x, weight, eps)
        return ordered_fp32.rms(x, weight, eps)

    def wide_read(self, streams, logits, weight, eps):
        factors = (1.0 + (-logits.double()).exp().float()).double().reciprocal().to(cpu.BF)
        a, b, c = (streams.float() * factors.float()[:, None]).unbind(-2)
        return self.rms((a + b + c).to(cpu.BF), weight, eps)

    def wide_write(self, streams, update, t, key, retention):
        if retention != 0.1:
            raise ValueError("Unexpected Flash retention")
        return ordered_fp32.write(streams, update, t[key + ".gains"])

    def activate(self, x, limit, *, routed):
        if limit != 16:
            raise ValueError("Unexpected Flash clamp")
        self.used["activation"] += 1
        return self.tables[routed][index(x)]

    def mix(self, slots, gains):
        if slots.shape != (1, 10, 1536) or gains.shape != (1, 10):
            raise ValueError("Expected ten Flash expert outputs")
        self.used["mix"] += 1
        return sum((slots.float() * gains[..., None]).unbind(1)).to(cpu.BF)

    def attention(self, q, k, v):
        self.used["attention"] += 1
        return short_attention(q, k, v, width=self.attention_width)

    def gdp(self, x, t, cfg, initial, *, project):
        g = cfg["gdp"]
        if (
            len(x) != 1
            or g["n_v_heads"] != 40
            or g["n_qk_heads"] != 40
            or g["qk_head_dim"] != 128
            or g["v_head_dim"] != 64
            or g["num_householder"] != 3
            or g["conv_kernel_size"] != 4
            or g["decay"]["lower_bound"] != -20
        ):
            raise ValueError("Expected one Flash recurrent token")
        self.used["gdp"] += 1
        raw = torch.cat([project(x, t, "w" + p) for p in "qkv"], dim=1)
        if initial is None:
            initial = cpu.GDPState(
                raw.new_zeros((3, raw.size(1))), raw.new_zeros((40, 64, 128), dtype=torch.float32)
            )
        window = torch.cat((initial.conv, raw))
        weights = torch.cat([t[p + "_conv1d.weight"] for p in "qkv"])
        z = sum((window.T.float() * weights.float()).unbind(-1))
        q, k, v = ordered_sigmoid.vector_silu(z).to(cpu.BF).split((5120, 15360, 7680))
        beta = self.beta[index(project(x, t, "w_beta")[0]), torch.arange(120, device=x.device)].view(40, 3)
        decay = t["factors"][index(project(x, t, "w_decay")[0]), torch.arange(40, device=x.device)]
        args = (q.view(40, 128), k.view(40, 3, 128), v.view(40, 3, 64), beta)
        if x.is_cuda:
            from vllm_cdna2.models.mistral5_nano import ordered_device

            y, state = ordered_device.recurrent(initial.memory, *args, decay, divide=True)
        else:
            y, state = ordered_fp32.recurrent(
                initial.memory * decay[:, None, None], *args, torch.zeros_like(decay)
            )
        gate = self.silu[index(project(x, t, "wo_gate"))].view(40, 64)
        output = self.rms(y.float() * gate, t["o_norm.weight"].view(40, 64), cfg["norm_eps"])
        return project(output.reshape(1, -1), t, "wo"), [cpu.GDPState(window[1:].clone(), state)]


class Aligned(Ordered):
    expert_project = staticmethod(expert_panel.project)

    def __init__(self):
        super().__init__(assisted=False)
        self.arithmetic = Arithmetic(self.device)

    def configure_draft(self):
        self.arithmetic.attention_width = draft_width()
        print(f"Flash draft attention lanes {self.arithmetic.attention_width}", flush=True)

    def transfer(self, tensors):
        dest = super().transfer(tensors)
        self.arithmetic.constants(tensors, dest)
        return dest

    def gate(self, x, t, moe):
        from vllm_cdna2.models.mistral5_nano.ordered_panel import project

        w = t["gate.weight"]
        if (
            x.shape != (1, 5632)
            or w.shape != (512, 5632)
            or not w.is_contiguous()
            or x.dtype != cpu.BF
            or w.dtype != cpu.BF
            or x.device != self.device
            or w.device != self.device
        ):
            raise ValueError("Unexpected Flash gate layout")
        self.counts["gate"] += 1
        scores = x.new_empty((1, 512), dtype=torch.float32)
        project(x.contiguous(), w, w, w, scores, "bf16")
        self.keys = scores[0] + t["router_biases"].float()
        return route(scores, t["router_biases"], moe)

    def last_margins(self):
        top = self.keys.topk(11).values
        gap = top[:-1] - top[1:]
        return dict(internal=float(gap[:9].min()), cutoff=float(gap[9]))

    def report(self):
        result = super().report()
        calls = self.arithmetic.used
        if (
            not calls["rms"]
            or not calls["attention"]
            or calls["mix"] != self.counts["gate"]
            or calls["activation"] < 2 * calls["mix"]
        ):
            raise ValueError("Incomplete Flash aligned arithmetic")
        result["dispatch"].update(calls)
        return result
