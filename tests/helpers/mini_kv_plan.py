from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.runtime import runtime


def check_worker(record, kind, identity, formats, *, method="none", rank=0):
    if method not in ("none", "dspark"):
        raise ValueError("Unexpected Mini KV method")
    cfg = models()[MINI]["config"]["text_config"]
    counts = [0] * cfg["num_hidden_layers"]
    for layer, _ in visits(cfg):
        counts[layer] += 1
    expected = dict(
        site_sha256=identity,
        model="vllm_cdna2.models.inkling2_mini.mini",
        experts="vllm_cdna2.models.inkling2.backend.moe",
        rank=rank,
        visits=counts,
        loop_passes=3,
        method=method,
        formats=list(formats),
        activation="nvfp4/mxfp8",
        mini_fusion=None,
        fusion_enabled=False,
    )
    if kind == "int8":
        expected.update(kv="int8_full_bf16_sliding", kv_scale="fp32_per_token_head")
    elif kind == "control":
        expected.update(kv="bfloat16")
    else:
        raise ValueError("Unknown Mini KV build")
    if (
        record.get("vllm", "").split("+")[0] != runtime()["vllm"]
        or "dspark_fusion" in record
        or ("kv_scale" in record) != (kind == "int8")
        or any(k not in record or record[k] != v for k, v in expected.items())
    ):
        raise ValueError("Wrong Mini KV site, worker, passes or precision")
