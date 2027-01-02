"""Offline Inkling DSpark contracts and bounded staging. No framework imports."""

import argparse
import json
import math
import os
import tempfile
import urllib.request
from pathlib import Path

from vllm_cdna2.catalog import MINI, git_blob_id, models
from vllm_cdna2.io import sha
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.models.inkling2_mini import mini_profiles

SMALL = "thinkingmachines/Inkling-2-Small"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
WEIGHT = "mtp.safetensors"
TARGET_WEIGHT = "model-00001-of-00001.safetensors"
LIMIT = 635801416
ARCH = "Inkling2DSparkModel"
VARIANTS = ("original",)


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


def validate_spec(spec, capture, *, sampler="greedy"):
    from vllm_cdna2.plugin import METHOD

    c = profile()
    target, draft = spec.target_model_config, spec.draft_model_config
    parallel = spec.target_parallel_config
    tp = parallel.tensor_parallel_size
    hf = draft.hf_config
    if (
        target.hf_config.model_type != "inkling2_loop"
        or target.quantization != METHOD
        or target.hf_config.text_config.num_loop_passes != 3
        or type(tp) is not int
        or tp not in mini_profiles.ALLOWED_TP
        or (tp > 1 and not mini_profiles.allows_tp(getattr(target, "max_model_len", 4096), tp))
        or getattr(parallel, "data_parallel_size", 1) != 1
        or parallel.pipeline_parallel_size != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or type(spec.draft_tensor_parallel_size) is not int
        or spec.draft_tensor_parallel_size != tp
        or spec.num_speculative_tokens != c["block_size"] - 1
        or spec.method != "dspark"
        or sampler not in ("greedy", "probabilistic")
        or spec.draft_sample_method != sampler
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


def expected_dispatch(width_arm=None):
    from vllm_cdna2.models.inkling2_mini.mini_width import width

    c = profile()
    size = width(width_arm)
    return dict(
        method="dspark",
        speculator="MiniDSparkSpeculator",
        model=ARCH,
        module="vllm_cdna2.models.inkling2.backend.dspark",
        capture=c["target_layer_ids"],
        vocab=c["vocab_size"],
        steps=size.draft,
        **(
            dict(width_arm=width_arm, verified_width=size.verify, draft_rows=size.draft + 1)
            if width_arm
            else {}
        ),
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
    from vllm_cdna2.models.inkling2_mini.mini_width import ENV, check_worker

    if hasattr(draft, "config"):
        config = draft.config
        vocab = getattr(config, "vocab_size", None)
        if type(vocab) is not int or vocab <= 0:
            raise ValueError("DSpark draft config is missing global vocab_size")
    else:
        # Synthetic CPU bindings without a config may only supply the local
        # vocabulary used by dspark_argmax/sampling.
        vocab = getattr(draft, "valid_vocab", None)
        if type(vocab) is not int or vocab <= 0:
            raise ValueError("DSpark draft is missing valid_vocab")
    record = dict(
        method="dspark",
        speculator=type(worker).__name__,
        model=type(draft).__name__,
        module=type(draft).__module__,
        capture=list(target.model.aux_hidden_state_layers),
        vocab=vocab,
        steps=worker.num_speculative_steps,
        embedding_norm=type(draft.model.embed_norm).__name__,
        shared=True,
        windows=[owner.sliding_window for owner in owners],
        backend=owners[0].get_attn_backend().get_name(),
        kv=str(worker.dtype).removeprefix("torch."),
        non_causal=worker.requires_non_causal,
    )
    arm = os.environ.get(ENV)
    if arm is not None:
        record.update(check_worker(worker, arm))
    if record != expected_dispatch(arm):
        raise ValueError(f"Unexpected DSpark worker: {record}")
    return record


def layer_shapes(c, *, separate_context):
    """BF16 decoder layers in checkpoint order, including Inkling's separate context path."""
    h, d, m = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    q, k = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    layer = {
        **({"dflare_norm": (h,)} if separate_context else {}),
        "input_layernorm": (h,),
        "post_attention_layernorm": (h,),
        "self_attn.q_norm": (d,),
        "self_attn.k_norm": (d,),
        **({"self_attn.k_norm_ctx": (d,)} if separate_context else {}),
        "self_attn.q_proj": (q, h),
        "self_attn.k_proj": (k, h),
        "self_attn.v_proj": (k, h),
        **({"self_attn.k_proj_ctx": (k, h), "self_attn.v_proj_ctx": (k, h)} if separate_context else {}),
        "self_attn.o_proj": (h, q),
        "mlp.gate_proj": (m, h),
        "mlp.up_proj": (m, h),
        "mlp.down_proj": (h, m),
    }
    return {
        f"layers.{i}.{key}.weight": shape
        for i in range(c["num_hidden_layers"])
        for key, shape in layer.items()
    }


def shapes(c):
    h = c["hidden_size"]
    r, n = c["markov_rank"], c["num_hidden_layers"]
    return {
        "fuse_weight": (n + 1, len(c["target_layer_ids"])),
        "mask_embed": (h,),
        "norm.weight": (h,),
        "markov_head.dflare_norm.weight": (h,),
        "markov_head.markov_w1.weight": (c["padded_vocab_size"], r),
        "markov_head.rnn_proj.weight": (3 * r, 2 * r + 2 * h),
        "markov_head.rnn_proj.bias": (3 * r,),
        "markov_head.hidden_out.weight": (h, r),
        "markov_head.hidden_out.bias": (h,),
        **layer_shapes(c, separate_context=True),
    }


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


def draft_lock(variant="original"):
    """Keep the original receipt byte-compatible with the fixed benchmark."""
    weight = assets()[WEIGHT]
    if variant != "original":
        raise ValueError("Unknown Mini DSpark variant")
    return dict(target_revision=REVISION, tensors=len(shapes(profile())), **weight)


def verify_draft(directory, variant="original"):
    root = Path(directory)
    files = assets()
    lock = draft_lock(variant)
    names = {p.name for p in root.iterdir()}
    if WEIGHT not in names:
        raise ValueError(
            f"Missing {WEIGHT} in {root}. Add the pinned Mini draft or set "
            "speculative_config.model to its directory."
        )
    required = {"config.json", WEIGHT}
    if names != required:
        # The publisher layout is specific to the original draft. Keep
        # independently staged drafts strictly two-file.
        if variant != "original" or TARGET_WEIGHT not in names:
            raise ValueError("Expected the Mini snapshot or a dedicated Mini config and MTP directory")
        required.update((TARGET_WEIGHT, "hf_quant_config.json"))
        if any(n.endswith(".safetensors") and n not in required for n in names):
            raise ValueError("Unexpected Mini weight shard")
    if any(p.is_symlink() or not p.is_file() for p in (root / name for name in required)):
        raise ValueError("Expected regular staged Mini draft files")
    config = (root / "config.json").read_bytes()
    if git_blob_id(config) != files["config.json"]["git_blob"]:
        raise ValueError("Incorrect Mini config revision")
    path = root / WEIGHT
    if path.stat().st_size != lock["size"] or sha(path) != lock["sha256"]:
        raise ValueError("Mini DSpark size or SHA-256 mismatch")
    check_header(path, shapes(profile()))
    return lock


def snapshot_loaders(target, draft, spec, draft_path):
    """Check the effective loader restrictions, separately from file integrity."""
    root = spec.target_model_config.model
    if root != spec.model or draft_path != root:
        raise ValueError("Expected the same Mini snapshot for both loaders")
    check_loaders(target, draft)
    return dict(root=root, target=TARGET_WEIGHT, draft=WEIGHT)


def check_loaders(target, draft):
    for model, name in ((target, TARGET_WEIGHT), (draft, WEIGHT)):
        if getattr(model, "allow_patterns_overrides", None) != [name] or getattr(
            model, "secondary_weights", ()
        ):
            raise ValueError(f"Expected a single Mini weight file {name}")


def runtime_draft(directory):
    return verify_draft(directory, os.environ.get("VLLM_CDNA2_DSPARK_VARIANT", "original"))


def copy_exact(src, dst, size):
    with dst.open("xb") as out:
        while size:
            chunk = src.read(min(1 << 20, size))
            if not chunk:
                raise ValueError("Truncated draft")
            out.write(chunk)
            size -= len(chunk)


def stage(checkpoint, output, local=None, cap_bytes=0, variant="original"):
    """Publish both files together on the same filesystem after verification."""
    files = assets()
    lock = draft_lock(variant)
    size = lock["size"]
    if output.exists() or output.resolve().is_relative_to(checkpoint.resolve()):
        raise ValueError("Use a fresh directory outside the Mini snapshot")
    config = (checkpoint / "config.json").read_bytes()
    if git_blob_id(config) != files["config.json"]["git_blob"]:
        raise ValueError("Expected the locked Mini snapshot")
    if local is not None and not local.is_file():
        raise ValueError("Missing explicit local MTP file")
    if local is None and variant == "original":
        local = checkpoint / WEIGHT
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "draft"
        root.mkdir()
        (root / "config.json").write_bytes(config)
        if local is not None and local.is_file():
            if local.stat().st_size != size:
                raise ValueError("Invalid local MTP size")
            with local.open("rb") as src:
                copy_exact(src, root / WEIGHT, size)
        elif cap_bytes == size:
            model = lock.get("draft_model", MINI)
            revision = lock.get("draft_revision", REVISION)
            url = f"https://huggingface.co/{model}/resolve/{revision}/{WEIGHT}"
            with urllib.request.urlopen(url, timeout=120) as src:
                if src.status != 200 or int(src.headers.get("Content-Length", size)) != size:
                    raise ValueError("Unexpected Mini draft response")
                copy_exact(src, root / WEIGHT, size)
        else:
            raise ValueError(f"Supply a local MTP or --cap-bytes {size}")
        result = verify_draft(root, variant)
        os.rename(root, output)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--cap-bytes", type=int, default=0)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
