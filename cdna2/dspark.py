"""Offline Inkling DSpark contracts and bounded staging. No framework imports."""

import argparse
import json
import math
import os
import tempfile
import urllib.request
from pathlib import Path

from .io import sha
from .models import MINI, git_blob_id, models
from .numerics import visits

SMALL = "thinkingmachines/Inkling-2-Small"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
WEIGHT = "mtp.safetensors"
LIMIT = 635801416
ARCH = "Inkling2DSparkModel"


def profile(name=MINI):
    if name not in (MINI, SMALL):
        raise ValueError("Expected native Inkling Mini or Small")
    cfg = models()[name]["config"]
    text, mtp = cfg["text_config"], cfg["mtp_config"]
    captures = mtp["target_layer_ids"]
    if (
        captures != sorted(set(captures))
        or captures[0] < 0
        or captures[-1] != len(visits(text))
        or mtp["hidden_size"] != text["hidden_size"]
        or mtp["markov_head_type"] != "rnn_hidden"
        or mtp["torch_dtype"] != "bfloat16"
        or mtp["q_bias"]
        or mtp["o_bias"]
        or mtp["block_size"] != 8
    ):
        raise ValueError("Incompatible Inkling DSpark configuration")
    return dict(
        mtp,
        vocab_size=text["unpadded_vocab_size"],
        padded_vocab_size=text["vocab_size"],
        final_logit_softcapping=text["final_logit_softcapping"],
    )


def validate_spec(spec, capture):
    from .plugin import METHOD

    c = profile()
    target, draft = spec.target_model_config, spec.draft_model_config
    parallel = spec.target_parallel_config
    hf = draft.hf_config
    if (
        target.hf_config.model_type != "inkling2_loop"
        or target.quantization != METHOD
        or target.hf_config.text_config.num_loop_passes != 3
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or spec.draft_tensor_parallel_size != 1
        or spec.num_speculative_tokens != c["block_size"] - 1
        or spec.method != "dspark"
        or spec.draft_sample_method != "greedy"
        or spec.rejection_sample_method != "standard"
        or spec.enable_adaptive_verification
        or spec.prefill_context_kv_only
        or spec.kv_cache_dtype not in ("auto", "bfloat16")
        or draft.quantization is not None
        or spec.quantization is not None
        or getattr(hf, "quantization_config", None) is not None
        or hf.architectures != [ARCH]
        or hf.is_causal is not False
        or hf.sample_from_anchor is not False
        or hf.draft_block_size != c["block_size"]
        or hf.dspark_block_size != spec.num_speculative_tokens
        or capture != tuple(c["target_layer_ids"])
        or any(type(i) is not int for i in capture)
        or str(draft.dtype).removeprefix("torch.") != "bfloat16"
    ):
        raise ValueError("Invalid Mini DSpark method, capture, precision or parallelism")
    for key, value in c.items():
        if key not in ("block_size", "torch_dtype") and getattr(hf, key, None) != value:
            raise ValueError(f"Unexpected Mini DSpark {key}")


def expected_dispatch():
    c = profile()
    return dict(
        method="dspark",
        speculator="MiniDSparkSpeculator",
        model=ARCH,
        module="cdna2_inkling.dspark",
        capture=c["target_layer_ids"],
        vocab=c["vocab_size"],
        steps=c["block_size"] - 1,
        embedding_norm="Inkling2RMSNorm",
        shared=True,
        windows=[1024, None, 1024],
        backend="TRITON_ATTN",
        kv="bfloat16",
        non_causal=True,
    )


def bindings(target, draft, worker):
    owners = [layer.self_attn.attn for layer in draft.model.layers]
    if (
        draft.model.embed_tokens is not target.model.embed_tokens
        or draft.model.embed_norm is not target.model.embed_norm
        or draft.lm_head is not target.lm_head
        or len({owner.layer_name for owner in owners}) != len(owners)
        or any(
            owner.get_attn_backend().get_name() != "TRITON_ATTN"
            or owner.kv_cache_dtype not in ("auto", "bfloat16")
            for owner in owners
        )
    ):
        raise ValueError("Incorrect DSpark bindings or KV owners")
    record = dict(
        method="dspark",
        speculator=type(worker).__name__,
        model=type(draft).__name__,
        module=type(draft).__module__,
        capture=list(target.model.aux_hidden_state_layers),
        vocab=draft.valid_vocab,
        steps=worker.num_speculative_steps,
        embedding_norm=type(draft.model.embed_norm).__name__,
        shared=True,
        windows=[owner.sliding_window for owner in owners],
        backend=owners[0].get_attn_backend().get_name(),
        kv=str(worker.dtype).removeprefix("torch."),
        non_causal=worker.requires_non_causal,
    )
    if record != expected_dispatch():
        raise ValueError(f"Unexpected DSpark worker: {record}")
    return record


def shapes(c):
    h, d, m = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    q, k = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    r, n = c["markov_rank"], c["num_hidden_layers"]
    result = {
        "fuse_weight": (n + 1, len(c["target_layer_ids"])),
        "mask_embed": (h,),
        "norm.weight": (h,),
        "markov_head.dflare_norm.weight": (h,),
        "markov_head.markov_w1.weight": (c["padded_vocab_size"], r),
        "markov_head.rnn_proj.weight": (3 * r, 2 * r + 2 * h),
        "markov_head.rnn_proj.bias": (3 * r,),
        "markov_head.hidden_out.weight": (h, r),
        "markov_head.hidden_out.bias": (h,),
    }
    layer = {
        "dflare_norm": (h,),
        "input_layernorm": (h,),
        "post_attention_layernorm": (h,),
        "self_attn.q_norm": (d,),
        "self_attn.k_norm": (d,),
        "self_attn.k_norm_ctx": (d,),
        "self_attn.q_proj": (q, h),
        "self_attn.k_proj": (k, h),
        "self_attn.v_proj": (k, h),
        "self_attn.k_proj_ctx": (k, h),
        "self_attn.v_proj_ctx": (k, h),
        "self_attn.o_proj": (h, q),
        "mlp.gate_proj": (m, h),
        "mlp.up_proj": (m, h),
        "mlp.down_proj": (h, m),
    }
    result.update({f"layers.{i}.{key}.weight": shape for i in range(n) for key, shape in layer.items()})
    return result


def check_header(path, expected):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 1 << 20:
            raise ValueError("Invalid draft header size")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    if header.keys() != expected.keys():
        raise ValueError(f"Unexpected draft names: {header.keys() ^ expected.keys()}")
    end = 0
    for name in sorted(header, key=lambda key: header[key]["data_offsets"][0]):
        tensor = header[name]
        start = end
        end += 2 * math.prod(expected[name])
        if (
            tuple(tensor["shape"]) != expected[name]
            or tensor["dtype"] != "BF16"
            or tensor["data_offsets"] != [start, end]
        ):
            raise ValueError(f"Incorrect draft shape, dtype or offsets for {name}")
    if path.stat().st_size != end + 8 + size:
        raise ValueError("Incorrect draft payload length")


def assets():
    target = models()[MINI]
    files = {a["name"]: a for a in target["files"]}
    if target["revision"] != REVISION or files[WEIGHT]["size"] != LIMIT:
        raise ValueError("Review DSpark against the new Mini revision")
    return files


def verify_draft(directory):
    root = Path(directory)
    files = assets()
    if {p.name for p in root.iterdir()} != {"config.json", WEIGHT}:
        raise ValueError("Use a dedicated Mini config and MTP directory")
    config = (root / "config.json").read_bytes()
    if git_blob_id(config) != files["config.json"]["git_blob"]:
        raise ValueError("Incorrect Mini config revision")
    path = root / WEIGHT
    if path.stat().st_size != LIMIT or sha(path) != files[WEIGHT]["sha256"]:
        raise ValueError("Mini DSpark size or SHA-256 mismatch")
    expected = shapes(profile())
    check_header(path, expected)
    return dict(target_revision=REVISION, tensors=len(expected), **files[WEIGHT])


def copy_exact(src, dst, size):
    with dst.open("xb") as out:
        while size:
            chunk = src.read(min(1 << 20, size))
            if not chunk:
                raise ValueError("Truncated draft")
            out.write(chunk)
            size -= len(chunk)


def stage(checkpoint, output, local=None, cap_bytes=0):
    """Publish both files together on the same filesystem after verification."""
    files = assets()
    if output.exists() or output.resolve().is_relative_to(checkpoint.resolve()):
        raise ValueError("Use a fresh directory outside the Mini snapshot")
    config = (checkpoint / "config.json").read_bytes()
    if git_blob_id(config) != files["config.json"]["git_blob"]:
        raise ValueError("Expected the locked Mini snapshot")
    if local is not None and not local.is_file():
        raise ValueError("Missing explicit local MTP file")
    local = local or checkpoint / WEIGHT
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "draft"
        root.mkdir()
        (root / "config.json").write_bytes(config)
        if local.is_file():
            if local.stat().st_size != LIMIT:
                raise ValueError("Invalid local MTP size")
            with local.open("rb") as src:
                copy_exact(src, root / WEIGHT, LIMIT)
        elif cap_bytes == LIMIT:
            url = f"https://huggingface.co/{MINI}/resolve/{REVISION}/{WEIGHT}"
            with urllib.request.urlopen(url, timeout=120) as src:
                if src.status != 200 or int(src.headers.get("Content-Length", LIMIT)) != LIMIT:
                    raise ValueError("Unexpected Mini draft response")
                copy_exact(src, root / WEIGHT, LIMIT)
        else:
            raise ValueError(f"Supply a local MTP or --cap-bytes {LIMIT}")
        result = verify_draft(root)
        os.rename(root, output)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--cap-bytes", type=int, default=0)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
