"""Offline loader for one pinned random Ergo fixture. No vLLM registration."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import read, sha
from vllm_cdna2.kernels.common.reference.reference import decode

LOCK = read(DATA / "tiny-ergo.lock.json")
BF = torch.bfloat16


def verify(root):
    root = Path(root)
    for name, expected in LOCK["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise ValueError(f"Missing or modified Tiny Ergo file: {name}")


def unpack(packed, scales):
    """Decode input-last MXFP4 with low nibble first. Reject reserved or overflowing scales."""
    if (
        packed.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or packed.ndim < 2
        or packed.size(-1) % 16
        or not packed.numel()
        or scales.shape != (*packed.shape[:-1], packed.size(-1) // 16)
        or (scales == 255).any()
    ):
        raise ValueError("Invalid MXFP4 bytes or scales")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 32)
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    values = torch.cat((table, -table))[codes.long()]
    # 2**-127 is a valid subnormal scale. Apply the exponent before BF16 rounding.
    values = torch.ldexp(values.double(), scales.int().reshape(-1, 1) - 127).to(BF)
    if not values.isfinite().all():
        raise ValueError("Nonfinite MXFP4 value")
    return values.reshape(*packed.shape[:-1], -1)


def scalar_bank(packed, scales):
    """Separate byte-at-a-time decoder. Keep [expert, output, input] throughout."""
    return torch.stack(
        [
            torch.tensor(
                decode(w.numpy().tobytes(), s.numpy().tobytes(), n=w.size(0), k=2 * w.size(1), fmt="mxfp4"),
                dtype=BF,
            )
            for w, s in zip(packed, scales, strict=True)
        ]
    )


def load(root):
    verify(root)
    raw = load_file(str(Path(root) / "model.safetensors"), device="cpu")
    if len(raw) != 75:
        raise ValueError("Expected all 75 Tiny Ergo tensors")
    return raw


def make_model(raw):
    """Translate release keys into the eager Transformers model, with no remote code."""
    import transformers
    from transformers.models.ergo.modeling_ergo import ErgoRMSNorm

    if transformers.__version__ != "5.25.1":
        raise ValueError("Recheck Ergo attention geometry before changing Transformers 5.25.1")
    # Geometry is fixed by the checked config. In particular Q width is 512, not 128.
    cfg = transformers.ErgoConfig(
        hidden_size=128,
        head_dim=64,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        first_dense_intermediate_size=512,
        num_dense_blocks=1,
        moe_intermediate_size=128,
        shared_intermediate_size=128,
        num_experts=256,
        num_experts_per_tok=8,
        sliding_window=512,
        max_position_embeddings=1048576,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    model = transformers.ErgoForCausalLM(cfg)
    for block in model.model.layers:
        # This Transformers version computes 128 // 8 instead of reading head_dim.
        attn = block.self_attn
        attn.head_dim = cfg.head_dim
        attn.scaling = cfg.head_dim**-0.5
        attn.qkv_proj = torch.nn.Linear(128, 1024, bias=False)
        attn.o_proj = torch.nn.Linear(512, 128, bias=False)
        attn.q_norm = ErgoRMSNorm(64, cfg.rms_norm_eps)
        attn.k_norm = ErgoRMSNorm(64, cfg.rms_norm_eps)

    remaining = raw.copy()
    state = {
        "model.embed_tokens.weight": remaining.pop("tok_embeddings.weight"),
        "model.norm.weight": remaining.pop("norm.weight"),
        "lm_head.weight": remaining.pop("output.weight"),
    }
    for i in range(4):
        key = f"layers.{i}."
        dest = "model." + key
        for old, new in (
            ("attention.wqkv.weight", "self_attn.qkv_proj.weight"),
            ("attention.wo.weight", "self_attn.o_proj.weight"),
            ("attention.q_norm.weight", "self_attn.q_norm.weight"),
            ("attention.k_norm.weight", "self_attn.k_norm.weight"),
            ("attention_norm.weight", "input_layernorm.weight"),
            ("post_attention_norm.weight", "post_attention_layernorm.weight"),
            ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
            ("post_ffn_norm.weight", "post_feedforward_layernorm.weight"),
            ("post_attention_residual.scale", "attention_residual_gate.weight"),
            ("post_ffn_residual.scale", "feedforward_residual_gate.weight"),
        ):
            state[dest + new] = remaining.pop(key + old)
        key += "feed_forward."
        dest += "mlp."
        for proj in ("up", "down"):
            if i == 0:
                state[dest + proj + "_proj.weight"] = remaining.pop(key + proj + ".weight")
                continue
            name = proj + "_proj"
            packed, scales = remaining.pop(key + name), remaining.pop(key + name + "_scale")
            if packed.shape != (256, 128, 64):
                raise ValueError("Unexpected expert geometry")
            state[dest + "experts." + name] = unpack(packed, scales).transpose(1, 2).contiguous()
            state[dest + "shared_experts." + name + ".weight"] = remaining.pop(
                key + "shared_" + name
            ).T.contiguous()
        if i:
            state[dest + "gate.linear.weight"] = remaining.pop(key + "gate_kernel").T.float()
            state[dest + "gate.e_score_correction_bias"] = remaining.pop(key + "router_bias")
            state[dest + "experts.post_expert_norm.weight"] = remaining.pop(key + "expert_output_norm.scale")
            state[dest + "shared_experts.norm.weight"] = remaining.pop(
                key + "shared_expert_output_norm.scale"
            )
    if remaining:
        raise ValueError(f"Unmapped tensors: {sorted(remaining)}")
    # Preserve the checkpoint's mixed precision, including FP32 embeddings and BF16 head.
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
