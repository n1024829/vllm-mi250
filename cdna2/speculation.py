"""The public Mini serving profiles. The bundled MTP has its own read-only mount."""

from pathlib import Path

from .models import MINI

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
    if name != "none" and (
        trial.get("model", MINI) != MINI
        or trial.get("runtime") != "plugin"
        or trial.get("tp", 1) != 1
        or trial.get("prefix_cache")
        or trial.get("temperature", 0) != 0
        or trial.get("mode", "eager") not in ("eager", "decode-graph")
        or trial.get("num_speculative_tokens", 7) != 7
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
        from .dflash import spec_args as dflash_args

        return dflash_args(trial)
    path = Path(trial["mtp"])
    if not path.is_absolute() or path == Path(trial.get("checkpoint", "/model")):
        raise ValueError("Expected a dedicated absolute Mini MTP path")
    # Explicit model avoids DSparkSpeculatorConfig.default_model inheriting
    # the target quantizer. Stock from_target strips the ModelOpt config.
    return dict(
        method="dspark",
        model=str(path),
        num_speculative_tokens=7,
        draft_sample_method="greedy",
        kv_cache_dtype="bfloat16",
        attention_backend="TRITON_ATTN",
    )
