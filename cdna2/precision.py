"""Validate the publisher's expert formats before any model weight is loaded."""
import re

EXPERT = re.compile(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight")
FORMATS = {
    "nvfp4": ("uint8", [1, 16], {"amax_denominator"},
              {"format": "nvfp4_e2m1", "block_size": 16, "rounding": "nearest",
               "scale_dtype": "float8_e4m3fn", "amax_type": "per_token",
               "scale_selection_rule": "fouroversix_mae"}),
    "mxfp8": ("float8_e4m3fn", [32, 32], {None, "ue8m0"},
              {"format": "mxfp8_e4m3", "block_size": 32, "rounding": "nearest", "scale_dtype": "ue8m0"}),
}


def expert_formats(sidecar, layers):
    if sidecar.get("quant_method") != "inkling2" or type(layers) is not int or layers <= 0:
        raise ValueError("Expected Inkling 2 precision metadata and a positive layer count")
    groups = sidecar["model"]["parameter_groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("No Inkling 2 parameter groups")
    formats = {}
    seen = set()
    for group in groups:
        fmt = group["compute_dtype"]
        if fmt in FORMATS:
            output, block, scales, activation = FORMATS[fmt]
            transform = fmt + "_nearest"
        elif fmt in ("float32", "bfloat16"):
            output, block, scales, activation, transform = fmt, [], {None}, None, "cast"
        else:
            raise ValueError(f"Unsupported compute dtype {fmt}")
        if (group.get("output_dtype") != output or group.get("weight_block_shape") != block
                or group.get("weight_scale_format") not in scales or group.get("weight_transform") != transform
                or group.get("required_activation_quantization") != activation):
            raise ValueError(f"Unsupported {fmt} weight or activation recipe")
        if not isinstance(group["tensors"], list) or not group["tensors"]:
            raise ValueError("Empty tensor group")
        for name in group["tensors"]:
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError(f"Invalid or duplicate tensor {name}")
            seen.add(name)
            if fmt not in FORMATS and ".mlp.experts." not in name:
                continue
            match = EXPERT.fullmatch(name)
            if not match or fmt not in FORMATS or int(match[1]) >= layers:
                raise ValueError(f"Unexpected expert tensor {name}")
            key = int(match[1]), match[2]
            if key in formats:
                raise ValueError(f"Duplicate expert projection {name}")
            formats[key] = fmt
    result = []
    for layer in range(layers):
        fmt = formats.get((layer, "w13"))
        if not fmt or fmt != formats.get((layer, "w2")):
            raise ValueError(f"Missing or inconsistent expert pair at layer {layer}")
        result.append(fmt)
    return tuple(result)
