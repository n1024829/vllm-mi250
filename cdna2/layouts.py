"""Checkpoint-specific metadata gates. Never materialise full tensors here."""
import math

from .models import models

ERGO = "Amazon-FMR/Ergo"


def ergo(config, source):
    pinned = models()[ERGO]
    if (config != pinned["config"] or config["quantization_config"] != {"quant_method": "mxfp4"}
            or source["model"] != ERGO or source["revision"] != pinned["revision"]
            or source["format"] != "mxfp4" or source["file"] != "model-00003-of-00065.safetensors"):
        raise ValueError("Unverified Ergo configuration, source or format")
    shapes = {
        "up_proj": ("U8", [256,4096,8192//2]), "up_proj_scale": ("U8", [256,4096,8192//32]),
        "down_proj": ("U8", [256,8192,4096//2]), "down_proj_scale": ("U8", [256,8192,4096//32]),
        "expert_output_norm.scale": ("F32", [256,8192]), "gate_kernel": ("BF16", [8192,256]),
        "router_bias": ("F32", [256]), "shared_up_proj": ("BF16", [8192,8192]),
        "shared_down_proj": ("BF16", [8192,8192]), "shared_expert_output_norm.scale": ("F32", [8192])}
    expected = {"layers.1.feed_forward."+k: v for k,v in shapes.items()}
    for t in source["tensors"]:
        if (expected.pop(t["tensor"], None) != (t["dtype"], t["shape"])
                or t["tensor_bytes"] != math.prod(t["shape"])*{"U8":1,"BF16":2,"F32":4}[t["dtype"]]):
            raise ValueError("Unexpected Ergo tensor, packing or scale block")
    if expected:
        raise ValueError("Missing Ergo tensors")
    return dict(scope="component", activation_verified=False, serving=False, block=32, packing=2)
