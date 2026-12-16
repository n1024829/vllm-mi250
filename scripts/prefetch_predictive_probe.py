"""Offline Triton verification of the two DSpark speculative fetch widths."""

import argparse
from pathlib import Path

from cdna2.io import save, sha
from scripts.prefetch_predictive import KERNEL


def run(mode, dest):
    import triton
    import triton.language as tl

    if triton.__version__ != "3.9.0":
        raise ValueError("Require offline Triton 3.9.0")
    dest.mkdir(parents=True)
    path = dest / "touch.py"
    path.write_text(KERNEL, encoding="utf8")
    ns = dict(__name__="predictive_probe", triton=triton, tl=tl)
    exec(compile(KERNEL, str(path.resolve()), "exec"), ns)
    fn = ns["_touch_w13"]
    info = dict(hardware=False, kernel=sha(path), mode=mode, widths={})
    for width in (8, 16):
        n = 2 * width
        if mode == "compile":
            from triton.backends.compiler import GPUTarget
            from triton.compiler import ASTSource
            from prefill_compile import inspect

            sig = dict(Previous="*i32", W="*u8", S="*u8", Scratch="*i32")
            attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
            src = ASTSource(fn, signature=sig, constexprs=dict(PICKS=n), attrs=attrs)
            obj = triton.compile(
                src, target=GPUTarget("hip", "gfx90a", 64), options=dict(num_warps=2, num_stages=1)
            )
            stats = inspect(obj, dest / f"touch{width}")
            assert stats["loads"] >= 3 and not stats["scratch"] and not stats["vgpr_spill_count"]
            info["widths"][width] = stats
        else:
            import numpy as np
            from dspark_interpret import Buffer

            rng = np.random.default_rng(215)
            w = np.zeros((128, 2304, 1152), np.uint8)
            s = np.zeros((128, 2304, 144), np.uint8)
            w[:, :, :64] = rng.integers(256, size=(128, 2304, 64), dtype=np.uint8)
            s[:, :, :8] = rng.integers(256, size=(128, 2304, 8), dtype=np.uint8)
            original = np.array([127, 0, 1, 127, 2, 3, -1, 128] + list(range(n - 8)), np.int32)
            outputs = []
            for ids in (original, original[::-1].copy(), original):
                y = np.full((n + 1, 72), -1, np.int32)
                expected = y.copy()
                for i, e in enumerate(ids):
                    if 0 <= e < 128 and e not in ids[:i]:
                        expected[i] = w[e, :, :64].reshape(72, -1).sum(1) + s[e, :, :8].reshape(72, -1).sum(1)
                fn[(n, 72)](*map(Buffer, (ids, w, s, y)), PICKS=n)
                np.testing.assert_array_equal(y, expected)
                outputs.append(y)
            assert np.array_equal(outputs[0], outputs[2]) and not np.array_equal(outputs[0], outputs[1])
            info["widths"][width] = dict(checks=3, blocks=n * 72)
        print(mode, width, flush=True)
    save(dest / "summary.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile", "interpret"))
    cli.add_argument("dest", type=Path)
    run(**vars(cli.parse_args()))
