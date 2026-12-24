"""Per-die Nano decode scenarios. No benchmark, placement or runtime changes."""

import argparse
import json
from functools import cache
from math import ceil, isfinite, prod

from vllm_cdna2.models.mistral5_nano.layout import layers, schema

# Published combined warm 4088+8 TP1 row-major rates. See the dated analysis.
MEASURED_TPS = {"MI210": 11.105, "MI250": 11.159}
BF16_TFLOPS = {"MI210": 181, "MI250": 362.1 / 2}
EXPERTS = 512
ROUTES = 10


@cache
def inventory():
    """Derive stored bytes and logical weights from the target loader schema."""
    entries = dict(schema())
    dense = resident = lookup = codes = scales = 0
    for key, (kind, shape, axis) in entries.items():
        size = prod(shape)
        if axis is not None:
            if key.endswith(".weight_scale"):
                scales += size
            else:
                codes += size
        elif key.endswith(".qscale_weight"):
            resident += size  # E8M0 after MXLinear.pack
        else:
            dense += size
            packed = key.removesuffix(".weight") + ".qscale_weight" in entries
            resident += size * (1 if packed else {"BF16": 2, "F32": 4}[kind])
            if key == "tok_embeddings.weight":
                lookup = size
    moe = sum(moe for _, _, moe in layers())
    if (moe, scales * 16) != (28, codes):
        raise ValueError("Revisit Nano expert bank geometry")
    return dict(dense=dense, resident=resident, lookup=lookup, codes=codes, scales=scales, moe=moe)


def scenario(
    device,
    users,
    context,
    *,
    tp=1,
    reuse="uniform",
    launches=0,
    launch_us=5,
    replay_us=10,
    link_gbs=100,
    collective_us=5,
    reserve_gib=0,
):
    """One token per user, simultaneous rows. Link and host costs are assumptions."""
    if (
        device not in MEASURED_TPS
        or type(users) is not int
        or not 1 <= users <= 32
        or type(context) is not int
        or not 1 <= context <= 1048576
        or type(tp) is not int
        or tp not in (1, 2)
        or type(launches) is not int
        or launches < 0
        or any(
            type(x) not in (int, float) or not isfinite(x) or x < 0
            for x in (launch_us, replay_us, link_gbs, collective_us, reserve_gib)
        )
        or link_gbs == 0
    ):
        raise ValueError("Invalid scenario")
    v = inventory()
    if reuse == "uniform":
        reads = EXPERTS * (1 - (1 - ROUTES / EXPERTS) ** users)
    elif reuse == "shared":
        reads = ROUTES
    elif reuse == "serial":
        reads = ROUTES * users
    else:
        raise ValueError("Unknown routing assumption")
    dense = v["dense"] - v["lookup"]
    expert = 2 * v["codes"] * ROUTES // EXPERTS
    total = v["dense"] + 2 * v["codes"]
    weights = v["resident"] + (v["codes"] + v["scales"]) // tp
    state = 24 * 64 * 128 * 4 + 3 * 16896 * 2
    # M2.32 target geometry: four recurrent blocks per request plus sparse pages and null block.
    cache_bytes = (1 + users * (4 + ceil(context / 1408))) * 1408 * 8 * 660
    # Paged.select returns causal positions directly through TOP. The graph
    # batches the ordered score/mix over a fixed capacity, even for masked keys.
    # Index loads are masked to the live length, but all launched lanes execute.
    graph = tp == users == 1 and 1 < context <= 4096
    maximum = next(n for n in (128, 2048, 4096) if n >= context) if graph else context
    index_reads = context if maximum > 2048 else 0
    index_lanes = 8 * ceil(maximum / 8) if index_reads else 0
    selected = min(2048, 1 << (max(16, maximum) - 1).bit_length())
    traffic = dict(
        dense=v["resident"] - 2 * v["lookup"] + users * 3072 * 2,
        expert_codes=v["codes"] * reads / EXPERTS / tp,
        expert_scales=v["scales"] * reads / EXPERTS / tp,
        recurrent=2 * users * 32 * state,
        sparse=users * 8 * (index_reads * 132 + selected * 528 + 660),
        # Write and read the projected and activated W1, W2 partials and expanded KV.
        intermediate=users
        * (
            v["moe"] * ROUTES * 2 * (2 * 4096 * 2 // tp + 768 * (2 if tp == 1 else 4))
            + 8 * selected * 512 * 4 * 2
        ),
    )
    moved = sum(traffic.values())
    flops = users * (
        2 * (dense + expert // tp)
        + 8 * (4 * 16 * 256 * selected + 2 * 4 * 128 * index_lanes)
        + 32 * 24 * 64 * 128 * 4
    )
    # Two ranks exchange one FP32 [rows,10,768] partial per MoE layer before gains.
    payload = (tp - 1) * v["moe"] * users * ROUTES * 768 * 4
    communication = payload / (link_gbs * 1e9) + (tp - 1) * v["moe"] * collective_us * 1e-6
    hbm = moved / 1.6e12
    compute = flops / (BF16_TFLOPS[device] * 1e12)
    ideal = max(hbm, compute)
    host = (replay_us + launches * launch_us) * 1e-6
    return dict(
        device=device,
        users=users,
        context=context,
        attention_width=selected,
        index_rows_read=index_reads,
        index_lanes=index_lanes,
        tp=tp,
        reuse=reuse,
        total_parameters=total,
        active_parameters=dense + expert + 3072,
        unpacked_values_per_rank=expert * users // tp,
        weight_bytes=weights,
        cache_bytes=cache_bytes,
        headroom_bytes=64 * 2**30 - weights - cache_bytes - ceil(reserve_gib * 2**30),
        traffic_bytes=traffic,
        flops_per_byte=flops / moved,
        hbm_ms=hbm * 1e3,
        compute_ms=compute * 1e3,
        ideal_ms=ideal * 1e3,
        host_ms=host * 1e3,
        collective_bytes=payload,
        collective_ms=communication * 1e3,
    )


def predict(device, users, context, **options):
    row = scenario(device, users, context, **options)
    anchor = scenario(device, 1, 4096)
    # Fit only the variable roofline term. Keep assumed overhead outside the scaling ratio.
    factor = (1000 / MEASURED_TPS[device] - anchor["host_ms"]) / anchor["ideal_ms"]
    ms = row["ideal_ms"] * factor + row["host_ms"] + row["collective_ms"]
    fits = row["headroom_bytes"] > 0
    return dict(
        **row,
        anchor_tps=MEASURED_TPS[device],
        factor=factor,
        projected_step_ms=ms if fits else None,
        projected_aggregate_tps=1000 * users / ms if fits else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", choices=("uniform", "shared", "serial"), default="uniform")
    parser.add_argument("--reserve-gib", type=float, default=0)
    parser.add_argument("--link-gbs", type=float, default=100)
    parser.add_argument("--launches", type=int, default=0)
    options = vars(parser.parse_args())
    for device in MEASURED_TPS:
        for tp in (1, 2):
            for context in (128, 2048, 4096, 32768, 262144):
                for users in (1, 2, 4, 8, 16, 32):
                    print(json.dumps(predict(device, users, context, tp=tp, **options), allow_nan=False))


if __name__ == "__main__":
    main()
