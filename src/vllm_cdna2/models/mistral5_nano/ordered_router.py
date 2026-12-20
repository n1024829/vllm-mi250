"""Single-row Nano router diagnostics with FP32 logits and stable selection."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import model


def logits(x, weight):
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    if (
        x.shape != (1, 3072)
        or weight.shape != (512, 3072)
        or x.dtype != cpu.BF
        or weight.dtype != cpu.BF
        or not x.is_cuda
        or not weight.is_contiguous()
        or weight.device != x.device
    ):
        raise ValueError("Expected single-row BF16 Nano router input")
    out = torch.empty((1, 512), dtype=torch.float32, device=x.device)
    ordered_mv[(64,)](
        x.contiguous().view(torch.uint16),
        weight.view(torch.uint16),
        out,
        512,
        3072,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def ordered_route(x, bias, *, vector_exp=False):
    # Apply bias only for ordering, and normalise the original scores.
    if vector_exp:
        from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import sigmoid

        scores = sigmoid(x)
    else:
        denom = 1.0 + (-x.double()).exp().float()
        scores = denom.double().reciprocal().float()
    ids = (scores + bias.float()).argsort(dim=-1, descending=True, stable=True)[:, :10].contiguous()
    weights = scores.gather(-1, ids)
    terms = weights.unbind(-1)
    # The pinned AVX2 reduction sums the scalar tail before the eight lanes.
    total = sum(terms[:8], terms[8] + terms[9])
    gains = (weights.double() / total[:, None].double()).float() * 3.16
    return gains, ids.int()


@contextmanager
def router(mode, *, panels=False):
    if mode not in ("ordered", "cpu_control", "gpu", "vector"):
        raise ValueError("Unknown router arithmetic")

    def single(w, p, x, reduce):
        if len(x) > 1:
            rows = [single(w, p, row, reduce) for row in x.split(1)]
            return tuple(torch.cat(part) for part in zip(*rows))
        if not w.serial_projections or w.tp != 1:
            raise ValueError("Expected serial TP1")
        if panels:
            from vllm_cdna2.models.mistral5_nano.ordered_panel import router_logits

            score = router_logits(x, w[p + "gate.weight"])
        else:
            score = logits(x, w[p + "gate.weight"])
        bias = w[p + "router_biases"]
        if mode == "cpu_control":
            gains, ids = (a.to(x.device) for a in model.route(score.cpu(), bias.cpu()))
        elif mode in ("ordered", "vector"):
            gains, ids = ordered_route(score, bias, vector_exp=mode == "vector")
        else:
            gains, ids = model.route(score, bias)
        latent = w.linear(x, p + "routed_expert_down_proj")
        mixed = reduce(w.partial(latent, ids, gains, p)).to(cpu.BF)
        norm = cpu.rms(mixed, w[p + "routed_expert_norm.weight"])
        return w.linear(norm, p + "routed_expert_up_proj"), ids

    with patch.object(model, "routed", single):
        yield
