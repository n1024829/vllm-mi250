"""Separate unpack and MFMA denormal behaviour on controlled, single-product dots."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import triton

from cdna2.io import save, sha
from cdna2.packed import Projection
from cdna2.reference import e2m1, e4m3fn, e8m0
from expert_loader_replay import kernel, sources
from expert_screen import config, generate, select
from fusion_reference import bf, unpack
from mini_loader import transform


def instrument(base, variant):
    """Keep the grouped dot intact, also store its weight operand before the dot."""
    src = (transform(base, variant) if variant in ("packed16", "exact16")
           else generate(base, variant))
    args = "    A,\n    W,\n    S,"
    dot = "        acc = tl.dot(a, tl.trans(w), acc)"
    if src.count(args) != 1 or src.count(dot) != 1:
        raise ValueError("Review probe against the current Mini source")
    return src.replace(args, args + "\n    Seen,").replace(
        dot, "        tl.store(Seen + n[:, None] * K + col[None, :], w)\n" + dot)


def fixture(case):
    nv = case == "nvfp4"
    p = Projection("nvfp4" if nv else "mxfp8", 1, 32, 128 if nv else 64, 1)
    if nv:
        pairs = [(1, 1), (2, 1), (3, 76), (7, 126), (8, 56), (6, 56), (12, 56), (0, 0)]
        value, scale = e2m1, e4m3fn
        # The two subnormal rows deliberately bypass Mini input quantisation.
        values = [1, 2**-15, 2**-14, 2**-24, 2**10, 0, -1, 16]
    else:
        if case == "boundary":
            # Both sides of the BF16 normal threshold, including E8M0 byte 0.
            pairs = [(56, 0), (56, 1), (1, 9), (1, 10), (1, 0), (72, 127), (48, 1), (64, 0)]
        elif case == "mxfp8":
            pairs = [(1, 113), (7, 118), (56, 113), (126, 118), (128, 113), (1, 10), (72, 127), (0, 118)]
        else:
            raise ValueError(case)
        value, scale = e4m3fn, e8m0
        values = [1, 2**-127, 2**-126, 2**-133, 2**8, 0, -1, .5]
    x = np.zeros((16, p.k), np.float32)
    x[:, 0] = values * 2
    w = np.zeros(p.weight_shape, np.uint8)
    scales = np.full(p.scale_shape, 56 if nv else 127, np.uint8)
    q, sc = zip(*(pairs * 4))
    w[0, :, 0] = q
    scales[0, :, 0] = sc
    weight = np.zeros((p.n, p.k), np.float32)
    weight[:, 0] = [value(a) * scale(b) for a, b in pairs * 4]
    if nv:
        return p, x.astype(np.float16), w, scales, weight.astype(np.float16)
    return p, bf(x), w, scales, bf(weight)


def hypotheses(x, weight, nv):
    """FP32 dot with a single nonzero product. No reduction-order dependence."""
    minimum = 2**-14 if nv else 2**-126
    a, b = [t.astype(np.float32) if nv else unpack(t) for t in (x[:, :1], weight[:, 0])]

    def flush(t, threshold):
        return np.where(np.abs(t) < threshold, np.float32(0), t)

    product = a * b
    input_ftz = flush(a, minimum) * flush(b, minimum)
    # The dot starts at +0, including when the product is -0.
    return {name: bf(v + np.float32(0)) for name, v in (
        ("ieee", product), ("inputs", input_ftz),
        ("inputs_and_output", flush(input_ftz, 2**-126)))}


def trial(fn, case, variant, mode):
    p, x, w, s, weight = fixture(case)
    nv = p.fmt == "nvfp4"
    if not nv and select(variant, p, s) != variant:
        raise ValueError("Unsupported MXFP8 scale domain")
    constants = config(p, 16)
    if variant in ("exact16", "packed16"):
        constants["LOADER"] = 3
    opts = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
    if mode == "compile":
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        dtype = "*fp16" if nv else "*bf16"
        types = [dtype, "*u8", "*u8", dtype, "*fp32", "*fp32", "*fp32",
                 "*i32", "*i32", "*i32", "*bf16", "i32"]
        signature = dict(zip((a for a in fn.arg_names if a not in constants), types, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
        src = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
    else:
        if mode == "device":
            import torch

            def buf(a, bf16=False):
                t = torch.from_numpy(a).cuda()
                return t.view(torch.bfloat16) if bf16 else t

            def words(t):
                return t.cpu().view(torch.int16).numpy().view(np.uint16)
        else:
            from fusion_interpret import buf

            def words(t):
                return t.a.view(np.uint16)

        seen = buf(np.full_like(weight, 0x5555), not nv)
        out = buf(np.full((16, 32), 0x5555, np.uint16), True)
        peak = buf(np.full(16, 1536, np.float32))
        one = buf(np.ones(1, np.float32))
        route = [buf(np.array(v, np.int32)) for v in (range(16), [0], [16])]
        obj = fn[(1, 1)](buf(x, not nv), buf(w), buf(s), seen, peak, one, one, *route, out, 16,
                         **constants, **opts)
    row = dict(case=case, variant=variant)
    if mode != "interpret":
        asm = obj.asm["amdgcn"]
        family = "v_mfma_f32_16x16x16" + ("f16" if nv else "bf16_1k")
        if "gfx90a" not in asm or family not in asm:
            raise ValueError("Expected a gfx90a matrix instruction")
        row.update(matrix=family, binary_sha256=sha256(obj.asm["hsaco"]).hexdigest())
    if mode != "compile":
        observed, actual = words(seen), words(out)
        expected = weight.view(np.uint16)
        models = hypotheses(x, weight, nv)
        row.update(operand_changes=int(np.count_nonzero(observed != expected)),
                   output_changes={k: int(np.count_nonzero(actual != v)) for k, v in models.items()},
                   distinct_predictions=int(np.count_nonzero(models["ieee"] != models["inputs_and_output"])),
                   observed_first_k=observed[:, 0].tolist(), output=actual.tolist())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "interpret", "device"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or not __debug__ or os.environ.get("TRITON_INTERPRET", "0") != str(int(args.mode == "interpret")):
        parser.error("Require a fresh output, assertions and matching interpreter mode")
    report = dict(mode=args.mode, device_execution=args.mode == "device", script=sha(__file__),
                  triton=triton.__version__, numpy=np.__version__, rows=[])
    with ExitStack() as stack:
        if args.mode == "device":
            import torch
            from cdna2.plugin import capability
            devices = capability(torch)
            if len(devices) != 1 or not devices[0]["supported"]:
                parser.error("Expected exactly one visible gfx90a GPU")
            report.update(device=devices[0], torch=str(torch.__version__))
        elif args.mode == "interpret":
            from fusion_interpret import cast, ti
            from prefill_interpret import dot
            stack.enter_context(patch.object(ti.InterpreterBuilder, "cast_impl", cast))
            stack.enter_context(patch.object(ti.InterpreterBuilder, "create_dot", dot))
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        base = sources()["mini"]
        for case, variants in (("nvfp4", ("control", "packed16", "exact16")),
                               ("mxfp8", ("control", "bits", "fold")), ("boundary", ("control",))):
            for variant in variants:
                src = instrument(base, variant)
                fn = kernel(src, temp / f"{case}_{variant}.py")
                row = trial(fn, case, variant, args.mode)
                row["source_sha256"] = sha256(src.encode()).hexdigest()
                report["rows"].append(row)
    save(args.output, report)
    for row in report["rows"]:
        if args.mode == "compile":
            continue
        results = row["output_changes"]
        if (row["operand_changes"] or not row["distinct_predictions"]
                or (results["ieee"] if args.mode == "interpret" else results["inputs_and_output"])):
            raise ValueError(f"Review the unpack and matrix results in {args.output}")


if __name__ == "__main__":
    main()
