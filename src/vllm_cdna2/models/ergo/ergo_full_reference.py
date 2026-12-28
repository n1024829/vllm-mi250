"""Keep stock eager Ergo dispatch and use a bounded, read-only expert store."""

from functools import lru_cache

import numpy as np
import torch
import transformers
from transformers.models.ergo.modeling_ergo import ErgoMoE

from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference import packed_cpu
from vllm_cdna2.kernels.common.reference.reference import e2m1, e8m0


@lru_cache(maxsize=1)
def decoder():
    """Check every finite byte/scale combination, including the signs of zero."""
    pairs = torch.tensor([[e2m1(i), e2m1(i >> 4)] for i in range(256)], dtype=torch.float64)
    scales = torch.tensor([e8m0(i) for i in range(255)], dtype=torch.float64)
    expected = (scales[:, None, None] * pairs).bfloat16()
    # Each row contains every packed byte, with the same scale for each block of 32.
    p = packed.Projection("mxfp4", 1, 255, 512, 1)
    raw = torch.arange(256, dtype=torch.uint8).expand(255, -1)
    scale = torch.arange(255, dtype=torch.uint8)[:, None].expand(-1, 16)
    actual = packed_cpu.decode(p, raw, scale).reshape_as(expected)
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        raise ValueError("Scalar and packed MXFP4 tables disagree")
    # A single lookup supplies both BF16 words in low-nibble-first order.
    return expected.view(torch.uint16).numpy().view(np.uint32).reshape(255, 256)


class Bank:
    """Indexable in the same [expert, input, output] order as eager Ergo."""

    def __init__(self, raw, scales):
        if (
            raw.ndim != 3
            or raw.dtype != np.uint8
            or scales.dtype != np.uint8
            or raw.shape[-1] % 16
            or scales.shape != (*raw.shape[:2], raw.shape[-1] // 16)
        ):
            raise ValueError("Invalid bank geometry")
        self.raw, self.scales = raw, scales
        self.visits = []

    def __getitem__(self, index):
        e = int(index)
        if not 0 <= e < len(self.raw):
            raise IndexError("Expert outside the bank")
        s = self.scales[e]
        if s.max() == 255:
            raise ValueError(f"Reserved E8M0 in expert {e}")
        w = self.raw[e]
        pairs = decoder()[s[..., None], w.reshape(*s.shape, 16)]
        rows = pairs.view(np.uint16).reshape(len(w), -1)
        values = torch.from_numpy(rows).view(torch.bfloat16)
        if s.max() >= 253 and not values.isfinite().all():
            raise ValueError(f"Nonfinite decoded weight in expert {e}")
        self.visits.append(e)
        return values.T.contiguous()


def build(weights):
    """Replace only the two expert storage attributes. No remapping or forced routes."""
    if transformers.__version__ not in ("5.25.1", "5.27.0"):
        raise ValueError("Recheck the eager Ergo interface before changing Transformers")
    width, count = weights["gate_kernel"].shape
    cfg = transformers.ErgoConfig(
        hidden_size=width,
        moe_intermediate_size=weights["up_proj"].shape[1],
        shared_intermediate_size=weights["shared_up_proj"].shape[1],
        num_experts=count,
        num_experts_per_tok=8,
        moe_routed_scaling_factor=8**0.5,
        rms_norm_eps=1e-12,
        experts_implementation="eager",
    )
    with torch.device("meta"):
        model = ErgoMoE(cfg)
    state = {
        "gate.linear.weight": weights["gate_kernel"].T.float(),
        "gate.e_score_correction_bias": weights["router_bias"],
        "experts.post_expert_norm.weight": weights["expert_output_norm.scale"],
        "shared_experts.norm.weight": weights["shared_expert_output_norm.scale"],
    }
    for name in ("up_proj", "down_proj"):
        delattr(model.experts, name)
        setattr(model.experts, name, Bank(weights[name].numpy(), weights[name + "_scale"].numpy()))
        state["shared_experts." + name + ".weight"] = weights["shared_" + name].T.contiguous()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def observe(model, x):
    """Map activation hooks back to token and route using the expert that was actually read."""
    out, hooks = {}, []
    up, down = model.experts.up_proj, model.experts.down_proj
    up.visits.clear()
    down.visits.clear()

    def router(module, args, result):
        out["router"], out["gamma"], out["ids"] = result

    def activation(module, args, result):
        mask = out["ids"].flatten() == up.visits[-1]
        for name, value in (("up", args[0]), ("activation", result)):
            if name not in out:
                out[name] = value.new_empty((len(mask), value.shape[-1]))
            out[name][mask] = value

    def capture(name):
        def hook(module, args, result):
            out[name] = result
            if name == "norm":
                out["down"] = args[0]

        return hook

    try:
        hooks.append(model.gate.register_forward_hook(router))
        hooks.append(model.experts.act_fn.register_forward_hook(activation))
        for module, key in (
            (model.experts.post_expert_norm, "norm"),
            (model.experts, "routed"),
            (model.shared_experts.up_proj, "shared_up"),
            (model.shared_experts.act_fn, "shared_activation"),
            (model.shared_experts.down_proj, "shared_down"),
            (model.shared_experts, "shared"),
        ):
            hooks.append(module.register_forward_hook(capture(key)))
        out["mlp"] = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    active = out["ids"].unique().tolist()
    if up.visits != active or down.visits != active:
        raise ValueError("Eager dispatch missed, repeated or reordered expert reads")
    return out
