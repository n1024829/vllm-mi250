"""Inco Mini DFlash2 contracts. Importable without torch, ROCm or vLLM."""

from pathlib import Path

from vllm_cdna2.catalog import DATA, MINI, models
from vllm_cdna2.io import read, sha

METHOD = "cdna2_dflash2"
VISITS = (5, 23, 41, 48)
CAPTURE = tuple(i + 1 for i in VISITS)
VOCAB = 200058
PADDED = 201024
MASK = 200056
TOKENS = 7
CAP = 30.0


def validate_config(config):
    # Validate *before* the stock Eagle3 offset. In particular -1 would
    # otherwise become a valid capture at visit zero.
    ids = config.get("target_layer_ids")
    if not isinstance(ids, (list, tuple)) or any(type(i) is not int for i in ids) or tuple(ids) != VISITS:
        raise ValueError("Unexpected Mini DFlash2 target_layer_ids")
    for key, expected in {
        "block_size": TOKENS + 1,
        "selector_top_k": 16,
        "selector_rank": 256,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "mask_token_id": MASK,
        "selector_softcap_mode": "after_correction",
        "final_logit_softcapping": CAP,
    }.items():
        if config.get(key) != expected:
            raise ValueError(f"Unexpected Mini DFlash2 {key}")


def verify_draft(directory):
    """Verify a local, dedicated two-file snapshot before vLLM sees it."""
    root = Path(directory)
    lock = read(DATA / "dflash2.lock.json")
    if models()[MINI]["revision"] != lock["target_revision"]:
        raise ValueError("Review DFlash2 against the new Mini revision")
    if not root.is_dir() or {p.name for p in root.iterdir()} != set(lock["files"]):
        raise ValueError("Expected only config.json and model.safetensors in the draft directory")
    for name, info in lock["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
            raise ValueError(f"Mini DFlash2 verification failed for {name}")
    validate_config(read(root / "config.json")["dflash_config"])
    return lock


def spec_args(trial):
    if (
        trial["runtime"] != "plugin"
        or trial.get("tp", 1) != 1
        or trial.get("prefix_cache")
        or trial.get("mode", "eager") not in ("eager", "decode-graph")
        or not Path(trial["draft"]).is_absolute()
    ):
        raise ValueError(
            "Mini DFlash2 requires TP1 plugin, eager or decode-graph, caching off and a local draft"
        )
    return dict(method=METHOD, model=str(trial["draft"]), num_speculative_tokens=TOKENS)


def bind_draft(target, draft):
    """Adapt only this draft after the stock loader has shared both tables."""
    from torch import nn

    inner = target.model
    model = draft.model
    validate_config(draft.config.dflash_config)
    if (
        tuple(inner.aux_hidden_state_layers) != CAPTURE
        or target.text_config.num_layer_visits != 48
        or target.text_config.vocab_size != VOCAB
        or target.text_config.padded_vocab_size != PADDED
        or draft.config.vocab_size != PADDED
        or model.has_separate_mask_embedding
        or model.embed_tokens is not inner.embed_tokens
        or draft.lm_head is not target.lm_head
    ):
        raise ValueError("Mini draft capture, vocabulary or shared weights do not match the target")
    # Stock scales after lookup. Include the live learned norm in the
    # draft lookup itself, leaving the target and its parameter names alone.
    model.embed_tokens = nn.Sequential(inner.embed_tokens, inner.embed_norm)
    # In v0.35 get_top_k_tokens masks org_vocab_size *before* local top-k.
    # The trained cap belongs on corrected edges, never on the unary logits.
    draft.candidate_logits_processor.org_vocab_size = VOCAB
    draft.candidate_logits_processor.soft_cap = None


def cap_edges(scores):
    return (scores / CAP).tanh() * CAP
