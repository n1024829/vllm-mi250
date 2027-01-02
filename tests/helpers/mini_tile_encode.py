"""Diagnostic MI210 comparison of separate and packed Mini tile encoding."""

import argparse
import json
import os
import statistics
import time
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Height and width, in generator order. Preserve the seed and first four inputs of #449.
SHAPES = {"A": (41, 81), "B": (121, 39), "C": (121, 39), "D": (640, 640), "E": (320, 480), "F": (480, 320)}
CASES = ("AB", "BA", "AA", "AC", "EF", "FE", "DE", "ED", "DD")
ORDERS = (("serial", "packed"), ("packed", "serial"))
REPEATS = 11


def plan(case):
    if case not in CASES:
        raise ValueError("Unregistered tile pair")
    grid = [[1, (SHAPES[k][0] + 39) // 40, (SHAPES[k][1] + 39) // 40] for k in case]
    sizes = [h * w for _, h, w in grid]
    ends = list(accumulate((4 * n + 1 for n in sizes), initial=0))
    if ends[-1] > 2050 or sum(sizes) + 2 > 514:
        raise ValueError("Exceeded the two-image 640-pixel budget")
    return grid, sizes, ends


def check_dispatch(case, arm, calls):
    _, sizes, ends = plan(case)
    if arm == "packed":
        expected = [ends] * 23
    elif arm == "serial":
        expected = [[0, 4 * n + 1] for n in sizes for _ in range(23)]
    else:
        raise ValueError("Unknown encoding path")
    if len(calls) != len(expected):
        raise ValueError("Missing or extra attention calls")
    for call, bounds in zip(calls, expected, strict=True):
        if call["causal"] is not False or call["q"] != bounds or call["k"] != bounds:
            raise ValueError("Cross-tile attention or incorrect dispatch")


def encode(embed, arm, pixels, grid, sizes):
    if arm == "packed":
        return embed(pixels, grid)
    if arm != "serial":
        raise ValueError("Unknown encoding path")
    outputs = []
    for tile, shape in zip(pixels.split(sizes), grid.split(1), strict=True):
        (output,) = embed(tile, shape)
        outputs.append(output)
    return tuple(outputs)


def summary(durations):
    if len(durations) != REPEATS or any(type(x) is not int or x <= 0 for x in durations):
        raise ValueError("Incomplete tile measurements")
    median = statistics.median(durations)
    return dict(
        samples_ns=durations,
        median_ns=median,
        min_ns=min(durations),
        max_ns=max(durations),
        tiles_per_second=2e9 / median,
    )


def run(root, first):
    if (
        os.getenv("SLURM_JOB_PARTITION") != "MI210"
        or not os.getenv("SLURM_JOB_ID", "").isdecimal()
        or os.getenv("SLURM_GPUS_ON_NODE") != "1"
    ):
        raise ValueError("Requires one allocated MI210")
    import torch
    from PIL import Image
    from safetensors import safe_open
    from vllm.models.inkling2.processing import Inkling2ImageProcessor

    from scripts.mini_reader_device import identity
    from tests.helpers.mini_image_reference import check, check_weights
    from vllm_cdna2.catalog import MINI, checkpoint_check, models
    from vllm_cdna2.models.inkling2.backend import vision
    from vllm_cdna2.models.inkling2_mini.mini import Inkling2LoopForConditionalGeneration as Target

    identity()
    check(not checkpoint_check(root, hash_weights=True), "Mini snapshot mismatch")
    order = next(order for order in ORDERS if order[0] == first)
    visual = vision.Inkling2VisionEncoder(models()[MINI]["config"]["vision_config"], 2304).eval().cuda()
    visual.per_image_linears = True
    with safe_open(root / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as source:
        weights = {
            k.removeprefix("model.visual."): source.get_tensor(k).cuda()
            for k in source.keys()
            if k.startswith("model.visual.")
        }
    with torch.inference_mode():
        check_weights(visual, weights)
    del weights
    generator = torch.Generator().manual_seed(449)
    images = {
        k: Image.fromarray(torch.randint(256, (*size, 3), generator=generator, dtype=torch.uint8).numpy())
        for k, size in SHAPES.items()
    }
    processor = Inkling2ImageProcessor()
    target = SimpleNamespace(visual=visual)

    def inputs(case):
        expected, sizes, _ = plan(case)
        data = processor.preprocess([images[k] for k in case])
        grid = data["vision_grid_thw"]
        pixels = data["vision_pixels"]
        check(
            grid.tolist() == expected
            and pixels.shape == (sum(sizes), 40, 40, 3)
            and pixels.dtype == torch.bfloat16,
            "Tile grid or pixels",
        )
        return pixels.cuda(), grid, sizes

    def embed(pixels, grid):
        return Target.embed_multimodal(target, vision_pixels=pixels, vision_grid_thw=grid)

    flash = vision.flash_attn_varlen_func

    def verify(case, controls):
        pixels, grid, sizes = inputs(case)

        def observed(*args, **kwargs):
            calls.append(
                dict(
                    causal=kwargs["causal"],
                    q=kwargs["cu_seqlens_q"].tolist(),
                    k=kwargs["cu_seqlens_k"].tolist(),
                )
            )
            return flash(*args, **kwargs)

        for arm in order:
            calls = []
            with patch.object(vision, "flash_attn_varlen_func", observed):
                result = encode(embed, arm, pixels, grid, sizes)
            check_dispatch(case, arm, calls)
            for key, output, n in zip(case, result, sizes, strict=True):
                check(
                    output.dtype == torch.bfloat16
                    and output.shape == (n, 2304)
                    and bool(torch.isfinite(output).all()),
                    "Invalid tile embedding",
                )
                check(torch.equal(output, controls[key]), f"Serial mismatch {case} {arm} {key}")
            print(
                json.dumps(
                    dict(case=case, arm=arm, exact=True, boundaries=plan(case)[2], attention_calls=len(calls))
                ),
                flush=True,
            )

    def single_inputs(key):
        data = processor.preprocess([images[key]])
        return data["vision_pixels"].cuda(), data["vision_grid_thw"]

    def measure(case, arm, prepared, controls):
        pixels, grid, sizes = prepared
        for _ in range(3):
            encode(embed, arm, pixels, grid, sizes)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        for _ in range(REPEATS):
            start = time.perf_counter_ns()
            output = encode(embed, arm, pixels, grid, sizes)
            torch.cuda.synchronize()
            durations.append(time.perf_counter_ns() - start)
            for key, part in zip(case, output, strict=True):
                check(torch.equal(part, controls[key]), f"Repeated encode drift {case} {arm} {key}")
            del output
        peak = torch.cuda.max_memory_allocated()
        print(
            json.dumps(
                dict(
                    diagnostic=True,
                    case=case,
                    arm=arm,
                    first=first,
                    peak_allocated=peak,
                    peak_reserved=torch.cuda.max_memory_reserved(),
                    extra_bytes=peak - base,
                    **summary(durations),
                ),
                allow_nan=False,
            ),
            flush=True,
        )

    with torch.inference_mode():
        controls = {}
        for key in images:
            (controls[key],) = embed(*single_inputs(key))
        for case in CASES:
            verify(case, controls)
        check(set(controls) == set(images), "Incomplete tile controls")
        check(not torch.equal(controls["B"], controls["C"]), "Changed tile ignored")
        for case in CASES:
            prepared = inputs(case)
            for arm in order:
                measure(case, arm, prepared, controls)
            del prepared
    print("Mini tile component check complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", choices=("serial", "packed"), required=True)
    run(Path("/model"), parser.parse_args().first)
