"""Public Mini profiles accept a shared snapshot or a dedicated draft mount."""

from pathlib import Path, PurePosixPath

from vllm_cdna2.catalog import MINI

METHODS = ("none", "dspark", "dflash2")


def method(trial):
    # A legacy draft path has only ever meant the external Inco checkpoint.
    name = trial.get("method", "dflash2" if trial.get("draft") is not None else "none")
    if name not in METHODS:
        raise ValueError(f"Unsupported speculation method {name!r}")
    if (trial.get("draft") is not None) != (name == "dflash2") or (trial.get("mtp") is not None) != (
        name == "dspark"
    ):
        raise ValueError("Specify dspark with mtp, dflash2 with draft, or none without either")
    from vllm_cdna2.models.inkling2_mini.mini_width import width

    sizes = width(trial.get("width_arm"))
    if "width_arm" in trial and (
        name != "dspark"
        or trial["width_arm"] is None
        or "dspark_variant" in trial
        or trial.get("max_seqs", 16) != 16
        or trial.get("chunk_budget", 512) != 512
        or trial.get("num_speculative_tokens") != sizes.draft
    ):
        raise ValueError("Expected an isolated Mini DSpark width trial")
    if name != "none" and (
        trial.get("model", MINI) != MINI
        or trial.get("runtime") != "plugin"
        or trial.get("tp", 1) != 1
        or trial.get("prefix_cache")
        or trial.get("temperature", 0) != 0
        or trial.get("mode", "eager") not in ("eager", "decode-graph")
        or trial.get("num_speculative_tokens", 7) != sizes.draft
        or trial.get("kv_cache_dtype", "auto") not in ("auto", "bfloat16")
    ):
        raise ValueError(
            "Expected Mini plugin TP1, BF16 KV, greedy seven-token draft, no cache, eager or decode-graph"
        )
    return name


def spec_args(trial):
    selected = method(trial)
    if selected == "none":
        return None
    if selected == "dflash2":
        from vllm_cdna2.models.inkling2_mini.dflash import spec_args as dflash_args

        return dflash_args(trial)
    # The two Docker mount points keep Linux syntax on Windows controllers.
    mtp = trial["mtp"]
    path = PurePosixPath(mtp) if mtp in ("/model", "/mtp") else Path(mtp)
    if not path.is_absolute():
        raise ValueError("Expected an absolute Mini MTP path")
    # Explicit model avoids DSparkSpeculatorConfig.default_model inheriting
    # the target quantizer. Stock from_target strips the ModelOpt config.
    from vllm_cdna2.models.inkling2_mini.mini_width import width

    sizes = width(trial.get("width_arm"))
    return dict(
        method="dspark",
        model=str(path),
        num_speculative_tokens=sizes.draft,
        **(dict(num_speculative_tokens_per_batch_size=sizes.schedule) if sizes.schedule else {}),
        draft_sample_method="greedy",
        kv_cache_dtype="bfloat16",
        attention_backend="TRITON_ATTN",
    )
