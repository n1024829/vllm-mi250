"""Diagnostic only. Time the stock Mini visual tower after its numerical gate."""

import argparse
import gc
import json
import math
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

COUNTS = dict(attention=23, qkv=23, output=23, mlp=23, projector=2, patch=1)
SAMPLES = 11


def distribution(values):
    if len(values) != SAMPLES or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Missing or invalid timing samples")
    return dict(median=statistics.median(values), minimum=min(values), maximum=max(values), samples=values)


def validate_call(q, k, v, kwargs, rows):
    if (
        kwargs.get("causal") is not False
        or kwargs.get("softmax_scale") != 0.125
        or any(tuple(t.shape) != (rows, 16, 64) for t in (q, k, v))
        or any(str(t.dtype) != "torch.bfloat16" for t in (q, k, v))
        or any(kwargs.get("max_seqlen_" + name) != max(257, rows) for name in ("q", "k"))
        or kwargs.get("cu_seqlens_q") is not kwargs.get("cu_seqlens_k")
        or kwargs.get("cu_seqlens_q") is None
    ):
        raise ValueError("Unexpected Mini attention dispatch")
    return kwargs["cu_seqlens_q"]


def instrument(stack, encoder, vision, rows, event):
    """Wrap one call at a time without retaining its large arguments."""
    spans = {key: [] for key in COUNTS}
    boundaries = []

    def wrap(module, name, key):
        original = getattr(module, name)

        def record(*args, **kwargs):
            if key == "attention":
                boundaries.append(validate_call(*args, kwargs, rows))
            start, end = event(), event()
            start.record()
            result = original(*args, **kwargs)
            end.record()
            spans[key].append((start, end))
            return result

        stack.enter_context(patch.object(module, name, record))

    wrap(vision, "flash_attn_varlen_func", "attention")
    for layer in encoder.backbone.layers:
        wrap(layer.self_attn.qkv_proj, "forward", "qkv")
        wrap(layer.self_attn.out_proj, "forward", "output")
        wrap(layer.mlp, "forward", "mlp")
    wrap(encoder.backbone.embeddings.patch_embedding, "forward", "patch")
    for module in (encoder.proj_in, encoder.proj_out):
        wrap(module, "forward", "projector")
    return spans, boundaries


def totals(spans, boundaries, rows):
    if {key: len(pairs) for key, pairs in spans.items()} != COUNTS:
        raise ValueError("Unexpected component counts")
    if len(boundaries) != 23 or any(seq.tolist() != [0, rows] for seq in boundaries):
        raise ValueError("Unexpected image boundary")
    return {key: sum(a.elapsed_time(b) for a, b in pairs) for key, pairs in spans.items()}


def measure(encoder, vision, fixtures, reverse):
    import torch
    from PIL import Image
    from vllm.models.inkling2.processing import Inkling2ImageProcessor

    cuda = torch.cuda
    flash = vision.flash_attn_varlen_func
    generator = torch.Generator().manual_seed(447)
    # Regenerate the same images in both orders, independently of timing.
    images = [
        (h, w, Image.fromarray(torch.randint(256, (h, w, 3), dtype=torch.uint8, generator=generator).numpy()))
        for h, w in fixtures
    ]
    processor = Inkling2ImageProcessor()
    for height, width, image in reversed(images) if reverse else images:
        positions = ((height + 39) // 40) * ((width + 39) // 40)
        rows = 4 * positions + 1
        data = processor.preprocess([image])
        pixels = data["vision_pixels"].cuda()
        grid = data["vision_grid_thw"]
        ref = encoder(pixels, grid)
        if (
            tuple(ref.shape) != (positions, 2304)
            or ref.dtype != torch.bfloat16
            or not torch.isfinite(ref).all()
        ):
            raise ValueError("Invalid stock output")

        def verify(expected, output):
            if not torch.equal(expected, output):
                raise ValueError("Stock output changed")

        def event():
            return cuda.Event(enable_timing=True)

        timings = {key: [] for key in (*COUNTS, "preprocess", "tower", "instrumented")}
        peaks = []
        for i in range(3 + SAMPLES):
            cuda.synchronize()
            start = time.perf_counter_ns()
            current = processor.preprocess([image])
            cpu = (time.perf_counter_ns() - start) / 1e6
            if not all(torch.equal(current[k], data[k]) for k in ("vision_pixels", "vision_grid_thw")):
                raise ValueError("Image preprocessing changed")
            with ExitStack() as stack:
                spans, boundaries = instrument(stack, encoder, vision, rows, event)
                a, b = event(), event()
                a.record()
                observed = encoder(pixels, grid)
                b.record()
            cuda.synchronize()
            stages = totals(spans, boundaries, rows)
            verify(ref, observed)
            del observed, spans, boundaries
            cuda.synchronize()
            base = cuda.memory_allocated()
            cuda.reset_peak_memory_stats()
            c, d = event(), event()
            c.record()
            plain = encoder(pixels, grid)
            d.record()
            cuda.synchronize()
            peak = cuda.max_memory_allocated()
            verify(ref, plain)
            del plain
            if i >= 3:
                values = dict(stages, preprocess=cpu, tower=c.elapsed_time(d), instrumented=a.elapsed_time(b))
                for key, value in values.items():
                    timings[key].append(value)
                peaks.append(
                    dict(base=base, peak=peak, increment=peak - base, output=ref.numel() * ref.element_size())
                )
        print(
            json.dumps(
                dict(
                    diagnostic=True,
                    reverse=reverse,
                    height=height,
                    width=width,
                    positions=positions,
                    encoder_rows=rows,
                    dispatch=f"{flash.__module__}.{flash.__name__}",
                    calls=COUNTS,
                    milliseconds={k: distribution(v) for k, v in timings.items()},
                    allocated_bytes=peaks,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        del ref, pixels


if __name__ == "__main__":
    import torch

    from tests.helpers.mini_image_reference import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        checked = run(Path("/model"), large=args.large)
        gc.collect()
        measure(*checked, args.reverse)
