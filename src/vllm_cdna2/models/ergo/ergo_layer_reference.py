"""Eager Transformers reference for a single Ergo MoE with a compact expert bank."""

import numpy as np
import torch
import transformers
from transformers.models.ergo.modeling_ergo import ErgoMoE, ErgoTopkRouter

from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.kernels.common.reference import packed_cpu
from vllm_cdna2.kernels.common.reference.reference import e2m1, e8m0


def decode_checked(raw, scales):
    """Decode with scalar-derived NumPy tables and compare every BF16 word to the packed path."""
    count, n, half = raw.shape
    p = packed.Projection("mxfp4", count, n, 2 * half, 1)
    if (
        raw.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or scales.shape != p.scale_shape
        or scales.max() == 255
    ):
        raise ValueError("Bad Ergo MXFP4 layout or reserved scale")
    pairs = np.array([(e2m1(i), e2m1(i >> 4)) for i in range(256)], dtype=np.float32)
    factors = np.array([e8m0(i) for i in range(256)], dtype=np.float32)
    result = torch.empty((count, p.k, n), dtype=torch.bfloat16)
    for expert in range(count):
        matrix = torch.empty((n, p.k), dtype=torch.bfloat16)
        for first in range(0, n, 256):
            rows = slice(first, first + 256)
            w, s = raw[expert, rows], scales[expert, rows]
            values = pairs[w.numpy()].reshape(len(w), -1, 32)
            values *= factors[s.numpy()][..., None]
            ref = torch.from_numpy(values.reshape(len(w), p.k)).bfloat16()
            actual = packed_cpu.decode(p, w, s)
            if not ref.isfinite().all() or not torch.equal(ref.view(torch.int16), actual.view(torch.int16)):
                raise ValueError(
                    f"MXFP4 decode mismatch in compact expert {expert}, tile starting at {first}"
                )
            matrix[rows] = ref
        result[expert].copy_(matrix.T)
    return result


def build(weights, ids):
    """Only the expert storage is compact. The stock router always sees every expert."""
    if transformers.__version__ not in ("5.25.1", "5.27.0"):
        raise ValueError("Recheck Ergo eager hooks before changing Transformers")
    width, experts = weights["gate_kernel"].shape
    cfg = transformers.ErgoConfig(
        hidden_size=width,
        moe_intermediate_size=weights["up_proj"].shape[1],
        shared_intermediate_size=weights["shared_up_proj"].shape[1],
        num_experts=len(ids),
        num_experts_per_tok=8,
        moe_routed_scaling_factor=8**0.5,
        rms_norm_eps=1e-12,
        experts_implementation="eager",
    )
    with torch.device("meta"):
        model = ErgoMoE(cfg)
        cfg.num_experts = experts
        model.gate = ErgoTopkRouter(cfg)
    state = {
        "gate.linear.weight": weights["gate_kernel"].T.float(),
        "gate.e_score_correction_bias": weights["router_bias"],
        "experts.post_expert_norm.weight": weights["expert_output_norm.scale"],
        "shared_experts.norm.weight": weights["shared_expert_output_norm.scale"],
    }
    for name in ("up_proj", "down_proj"):
        state["experts." + name] = decode_checked(weights[name], weights[name + "_scale"])
        state["shared_experts." + name + ".weight"] = weights["shared_" + name].T.contiguous()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def observe(model, ids, x):
    """Retain eager route order. Only remap expert addresses immediately before dispatch."""
    result, hooks, activations = {}, [], []
    mapping = {global_id: local for local, global_id in enumerate(ids)}

    def router(module, args, out):
        result["router"], result["gamma"], result["ids"] = out

    def compact(module, args):
        hidden, selected, gamma = args
        if selected.shape != (1, 8) or sorted(selected[0].tolist()) != sorted(ids):
            raise ValueError("Router selected an unstaged expert")
        local = torch.tensor([[mapping[i] for i in selected[0].tolist()]])
        result["local"] = local
        return hidden, local, gamma

    def activation(module, args, out):
        activations.append((args[0], out))

    def capture(key):
        def hook(module, args, out):
            result[key] = out
            if key == "norm":
                result["down"] = args[0]

        return hook

    try:
        hooks.append(model.gate.register_forward_hook(router))
        hooks.append(model.experts.register_forward_pre_hook(compact))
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
        result["mlp"] = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    # Eager iterates unique local expert IDs in increasing order, once per expert.
    if len(activations) != 8:
        raise ValueError("Expected one eager activation per expert")
    for index, key in enumerate(("up", "activation")):
        result[key] = torch.cat([pair[index] for pair in activations])[result["local"][0]]
    return result


def projections_fp64(model, x, stages):
    """Diagnostic only. Keep eager inputs fixed, change just the accumulation precision."""

    def project(a, matrix):
        # Bound the double-precision working set on the desktop.
        return torch.cat([a.double() @ tile.double() for tile in matrix.split(512, dim=1)], dim=1).bfloat16()

    result = {}
    for name in ("up", "down"):
        routed = getattr(model.experts, name + "_proj")
        shared = getattr(model.shared_experts, name + "_proj").weight.T
        values = x.expand(8, -1) if name == "up" else stages["activation"]
        result[name] = torch.cat(
            [project(values[i : i + 1], routed[e]) for i, e in enumerate(stages["local"][0].tolist())]
        )
        result["shared_" + name] = project(x if name == "up" else stages["shared_activation"], shared)
    return result
