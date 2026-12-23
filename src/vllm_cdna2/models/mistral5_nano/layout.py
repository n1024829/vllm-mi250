"""Exact text inventory of the pinned Nano preview. No device imports."""

import os
from functools import cache

from vllm_cdna2.models.mistral5.mistral5 import fixture

VISION = ("vision_encoder.", "vision_language_adapter.", "pre_mm_projector_norm.", "patch_merger.")
TARGET = "CDNA2NanoForCausalLM"
DRAFT = "CDNA2NanoMTP"


def petit_tiles(*, candidate, draft):
    """Read once per target, before allocating the expert banks."""
    if draft:
        return (0, 0)
    widths = []
    for part in ("W1", "W2"):
        name = f"VLLM_CDNA2_NANO_PETIT_{part}"
        value = os.getenv(name, "0")
        if value not in ("0", "8", "16", "32"):
            raise ValueError(f"Expected {name}=0, 8, 16 or 32")
        widths.append(int(value))
    if any(widths) and not candidate:
        raise ValueError("Petit tiles require the ordered Nano 4K target")
    return tuple(widths)


def single_widths(tiles):
    """Read once before capture. No setting preserves the M2.22 launches."""
    value = os.getenv("VLLM_CDNA2_NANO_SINGLE")
    if value is None:
        return None
    parts = value.split("/")
    if tiles != (32, 32) or len(parts) != 2 or any(w not in ("8", "16", "32") for w in parts):
        raise ValueError("VLLM_CDNA2_NANO_SINGLE requires W1/W2 widths and Petit 32/32 storage")
    return tuple(map(int, parts))


@cache
def config():
    return fixture("nano")[0]["config"]


def layers():
    pattern = config()["hybrid_layer_pattern"]
    for i, kind in enumerate(pattern):
        if kind != "E":
            yield i, kind, pattern[i + 1 : i + 2] == "E"


def hf_config(draft=False):
    # A separate HF config keeps stock Mistral parsing and quantization
    # heuristics away from these already packed tensors.
    kinds = (
        ["attention"]
        if draft
        else [{"M": "mamba", "*": "attention", "-": "mlp"}[kind] for _, kind, _ in layers()]
    )
    return dict(
        model_type="cdna2_nano",
        architectures=[DRAFT if draft else TARGET],
        hidden_size=3072,
        num_hidden_layers=len(kinds),
        layers_block_type=kinds,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=262144,
        intermediate_size=12288,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        max_position_embeddings=1048576,
        rms_norm_eps=1e-5,
        bos_token_id=1,
        eos_token_id=2,
    )


def schema(draft=False):
    """Yield raw keys with dtype, shape and axis sharded across TP ranks."""

    def mx(key, n, k):
        yield key + ".weight", ("BF16", (n, k), None)
        yield key + ".qscale_weight", ("F32", (n, k // 32), None)

    def norm(key, n=3072):
        return key + ".weight", ("BF16", (n,), None)

    def connection(key):
        for suffix in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            yield key + "." + suffix, ("BF16", (3,), None)

    if draft:
        yield from mx("mtp_linear", 3072, 6144)
        for key in ("mtp_norm_e", "mtp_norm_h", "mtp_norm"):
            yield norm(key)
    else:
        for key in ("tok_embeddings.weight", "output.weight"):
            yield key, ("BF16", (262144, 3072), None)
        yield norm("norm")
        yield "wide_residual_readout.read_logit", ("BF16", (3,), None)

    for i, kind, moe in [(0, "*", True)] if draft else layers():
        p = "mtp_layers.0." if draft else f"layers.{i}."
        a = p + "attention."
        if kind != "-":
            yield norm(p + "attention_norm")
            if not draft:
                yield from connection(p + "attention_connection")
        if kind == "M":
            for part, n in zip("qkv", (3072, 9216, 4608)):
                yield a + part + "_conv1d.weight", ("BF16", (n, 4), None)
                yield a + "w" + part + ".weight", ("BF16", (n, 3072), None)
            for part, n in (("beta", 72), ("decay", 24), ("gate", 1536)):
                key = "wo_gate" if part == "gate" else "w_" + part
                yield a + key + ".weight", ("BF16", (n, 3072), None)
            yield a + "wo.weight", ("BF16", (3072, 1536), None)
            yield norm(a + "o_norm", 1536)
            for key in ("A_log", "dt_bias"):
                yield a + "decay." + key, ("BF16", (24,), None)
        if kind == "*":
            for key, n in (("wq", 4096), ("wk", 256), ("wv", 256), ("indexer.wq_b", 512)):
                yield from mx(a + key, n, 3072)
            yield from mx(a + "wo", 3072, 4096)
            for key, n in (("k_norm", 128), ("q_input_norm", 3072)):
                for param in ("weight", "bias"):
                    yield a + "indexer." + key + "." + param, ("BF16", (n,), None)
            for key, n in (("weights_proj", 4), ("wk", 128)):
                yield a + "indexer." + key + ".weight", ("BF16", (n, 3072), None)
        if moe or kind == "-":
            yield norm(p + "ffn_norm")
            if not draft:
                yield from connection(p + "ffn_connection")
            f, n = ("shared_experts", 4096) if moe else ("ffn.ffn", 12288)
            yield from mx(p + f + ".w1", n, 3072)
            yield from mx(p + f + ".w2", 3072, n)
        if moe:
            yield norm(p + "shortcut_moe_pre_norm")
            if not draft:
                yield p + "shortcut_moe_reader.read_logit", ("BF16", (3,), None)
            yield p + "router_biases", ("F32", (512,), None)
            yield p + "gate.weight", ("BF16", (512, 3072), None)
            yield norm(p + "routed_expert_norm", 768)
            yield p + "routed_expert_down_proj.weight", ("BF16", (768, 3072), None)
            yield p + "routed_expert_up_proj.weight", ("BF16", (3072, 768), None)
            for e in range(512):
                for part, n, k, axis in ((1, 4096, 768, 0), (2, 768, 4096, 1)):
                    key = f"{p}experts.{e}.w{part}."
                    yield key + "weight", ("U8", (n, k // 2), axis)
                    yield key + "weight_scale", ("U8", (n, k // 32), axis)


def shard(shape, axis, rank, tp):
    if tp not in (1, 2) or not 0 <= rank < tp:
        raise ValueError("Nano requires TP1 or TP2")
    size, rem = divmod(shape[axis], tp)
    if rem:
        raise ValueError("Incomplete TP group")
    return size * rank, size
