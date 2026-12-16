"""Replay full Mini controller projections with CPU Triton, including changed inputs."""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.runtime.interpreter as ti

from cdna2.io import save, sha
from fusion_interpret import buf, cast
from prefill_interpret import dot
from scripts.fusion_reference import bf
from scripts.loop_down import K, LAYERS, N, SHORTLIST, STREAMS, WIDTHS, control, spec
from scripts.loop_down_cpu import inputs, oracle, weights
from scripts.loop_down_ops import _loop_down


def check(original, x, w, expected, arms):
    streams, tokens, _ = x.shape
    guard = 64
    data = np.empty(expected.size + 2 * guard, np.uint16)
    out = data[guard:-guard].reshape(expected.shape)
    args = buf(x, True), buf(w, True), buf(out, True)
    for arm in arms:
        data.fill(0x7fff)
        grid, constants, _ = spec(arm, streams, tokens)
        if arm in ("control", "tuned"):
            original[grid](*args, tokens, **constants)
        else:
            _loop_down[grid](*args, **constants)
        np.testing.assert_array_equal(out, expected, err_msg=arm)
        if not (np.all(data[:guard] == 0x7fff) and np.all(data[-guard:] == 0x7fff)):
            raise ValueError(f"Changed output guards for {arm}")
    return len(arms) * expected.size


def run(site, dest, checkpoint):
    if triton.__version__ != "3.9.0":
        raise ValueError("Expected Triton 3.9.0")
    dest.mkdir(parents=True)
    original = control(site)
    print("Checking Mini weights", flush=True)
    banks = weights(checkpoint)
    report = dict(device_execution=False, compiler=triton.__version__, complete=False, cases=[],
                  source=sha(Path(__file__).with_name("loop_down_ops.py")),
                  weights_sha256=sha256(banks).hexdigest())
    for idx, layer in enumerate(LAYERS):
        x = inputs(layer)
        w = banks[idx]
        expected = bf(oracle(x, w))
        # Reuse a full-width reference for the shorter prefixes to check row isolation.
        for streams in STREAMS:
            s = slice(0, 3) if streams == 3 else slice(3, 4)
            for width in WIDTHS:
                arms = ("control", *(("tuned",) if width != 1 else ()), *SHORTLIST)
                words = check(original, x[s, :width].copy(), w[s], expected[s, :width], arms)
                report["cases"].append(dict(layer=layer, streams=streams, width=width, arms=arms, words=words))
        print("Verified", layer, flush=True)
        save(dest / "summary.json", report)

    # Put small terms between large cancelling terms across 64/128/256 boundaries.
    # A split accumulator or lost tail changes the result.
    x = bf(np.ones((1, 1, K), np.float32))
    w = np.zeros((1, N, K), np.float32)
    w[:, :, [63, 128, 255, 4607]] = [2**25, 1, -(2**25), 0.5]
    w = bf(w)
    expected = bf(oracle(x, w))
    np.testing.assert_array_equal(expected, bf(np.full((1, 1, N), 0.5)))
    report["cancellation_words"] = check(original, x, w, expected, ("control", *SHORTLIST))
    report["words"] = sum(c["words"] for c in report["cases"])
    report["complete"] = True
    save(dest / "summary.json", report)
    print("Real-weight comparisons", report["words"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("site", "dest", "checkpoint"):
        cli.add_argument(key, type=Path)
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), patch.object(ti.InterpreterBuilder, "create_dot", dot):
        run(**vars(cli.parse_args()))
