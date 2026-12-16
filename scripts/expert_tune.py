"""Offline Mini loader comparison. Compile for gfx90a or replay on the CPU."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import triton

from cdna2.io import save, sha
from cdna2.models import MINI, checkpoint_check, checkpoint_identity, models
from expert_loader_replay import sources
from expert_screen import generate as previous
from scripts import expert_candidates as candidate, mini_loader
from scripts.mini_loader_device import inspect_launch


MODES = {"nvfp4": ("control", "packed16", "normal", "late"),
         "mxfp8": ("control", "bits", "trunc", "trunc_signed", "offset", "offset_signed")}


def params(fmt, mode, repeat, rows):
    cfg, opts = mini_loader.parameters("packed16" if mode == "packed16" else "control",
                                       repeat, fmt == "nvfp4", rows)
    return cfg, opts


def compile_one(fn, dest, fmt, mode, repeat, rows):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from prefill_compile import inspect

    cfg, opts = params(fmt, mode, repeat, rows)
    types = ["*fp16" if fmt == "nvfp4" else "*bf16", "*u8", "*u8", "*fp32", "*fp32", "*fp32",
             "*i32", "*i32", "*i32", "*bf16", "i32"]
    args = dict(zip((arg for arg in fn.arg_names if arg not in cfg), types, strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(args) if a != "R" or rows % 16 == 0}
    src = ASTSource(fn, signature=args, constexprs=cfg, attrs=attrs)
    obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
    tag = f"{fmt}_{mode}_r{rows}_w{13 if repeat == 8 else 2}"
    stats = inspect(obj, dest / tag)
    asm = obj.asm["amdgcn"]
    blocks = [b for b in re.split(r"^\.LBB\d+_\d+:", asm, flags=re.M) if "v_mfma" in b]
    if len(blocks) != 1 or stats["dots"] != 1 or not all("16x16x16" in op for op in stats["instructions"]):
        raise ValueError("Unexpected MFMA shape or loop")
    stats["vector"] = len(re.findall(r"^\s*v_\w+", asm, re.M))
    stats["loop_vector"] = len(re.findall(r"^\s*v_\w+", blocks[0], re.M))
    stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", asm)[1])
    stats["spill"] = any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count",
                                             "private_segment_fixed_size", "scratch"))
    print(tag, *(stats[k] for k in ("loop_vector", "vector", "vgpr_count", "sgpr_count",
                                     "occupancy", "spill")), flush=True)
    return dict(tag=tag, constants=cfg, options=opts, stats=stats, dispatch=inspect_launch(obj, mode, grouped=True))


def compile_probe(fn, fmt, mode):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    nv = fmt == "nvfp4"
    sig = dict(Packed="*u8", Scales="*u8", Out="*fp16" if nv else "*bf16")
    cfg = dict(BN=32, BK=128 if nv else 64, NV=nv, LOADER=3 if mode == "packed16" else 2)
    src = ASTSource(fn, signature=sig, constexprs=cfg,
                    attrs={(i,): [["tt.divisibility", 16]] for i in range(3)})
    obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                         options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
    return inspect_launch(obj, mode, grouped=False)


def interpret(funcs, fmt, report, args):
    from fusion_interpret import buf

    nv = fmt == "nvfp4"
    for name, raw, scales, expected, pairs in candidate.fixtures(fmt):
        for mode, env in funcs.items():
            if name != "direct" and mode != "control":
                continue
            result = np.full(expected.shape, 0x7bad, np.uint16)
            out = buf(result.view(np.float16) if nv else result, not nv)
            env["decode"][(len(raw),)](buf(raw), buf(scales), out, BN=32, BK=128 if nv else 64,
                                       NV=nv, LOADER=3 if mode == "packed16" else 2)
            candidate.compare_words(fmt, result, expected)
            print(fmt, name, mode, pairs, flush=True)
            report["probes"].append(dict(format=fmt, case=name, mode=mode, pairs=pairs,
                                         words=result.size, sha256=sha256(result).hexdigest()))
    if args.mini:
        for repeat in (8, 1):
            for rows, first in ((8, 0), (64, 1152), (128, 2272)):
                report["results"].extend(replay(args.mini, funcs, fmt, repeat, rows, first))


def replay(checkpoint, funcs, fmt, repeat, rows, first):
    from fusion_interpret import buf, ti
    from fusion_reference import bf, unpack, quantize
    from prefill_interpret import aligned, dot, reference, weights

    nv = fmt == "nvfp4"
    proj, k = ("w13", 2304) if repeat == 8 else ("w2", 1152)
    bank = weights(checkpoint, nv, proj, first)
    w, s, wm, den = bank
    if not candidate.eligible(fmt, w, s):
        raise ValueError("Unexpected control fallback on verified weights")
    rng = np.random.default_rng(8411 + rows)
    x = bf(rng.standard_normal((rows // repeat, k), dtype=np.float32))
    bits, maxima = quantize(unpack(x), nv)
    act = np.empty_like(bits, dtype=np.float16 if nv else np.uint16)
    peaks = np.zeros(len(act), np.float32)
    funcs["control"]["quantize"][(len(x),)](
        buf(x, True), buf(act, not nv), buf(peaks), K=k, B=4096 if repeat == 8 else 2048, NV=nv)
    np.testing.assert_array_equal(bits, act.view(np.uint16))
    if nv:
        np.testing.assert_array_equal(maxima.view(np.uint32), peaks.view(np.uint32))
    ids = np.array([np.roll([0, 1, 47, 63, 64, 95, 96, 127], i) for i in range(rows // 8)], np.int32)
    modes = ["control", candidate.PICKS[fmt]]
    if nv and rows > 8:
        modes.append("packed16")
    original = None
    for step, routed in enumerate((ids, 127 - ids, ids)):
        expected = reference(routed, act.astype(np.float32) if nv else unpack(bits), peaks, bank, nv, repeat)
        if original is None:
            original = expected
        elif np.array_equal(original, expected) != (step == 2):
            raise ValueError("Ineffective route perturbation or restoration")
        slots, owners, end = aligned(routed)
        # One negative owner with valid-looking slots, then one stale tile beyond Padded.
        n = int(end[0])
        route = (np.append(slots[:n], np.zeros(32, np.int32)),
                 np.append(owners[:n // 16], np.array([-1, 3], np.int32)), end + 16)
        for mode in modes:
            cfg, _ = params(fmt, mode, repeat, rows)
            cfg["N"] = 32
            out = np.full((rows + 1, 32), 0x7bad, np.uint16)
            with patch.object(ti.InterpreterBuilder, "create_dot", dot):
                funcs[mode]["grouped"][(len(route[1]), 1)](
                    buf(act, not nv), buf(w), buf(s), buf(peaks), buf(wm), buf(den),
                    *map(buf, route), buf(out, True), rows, **cfg)
            np.testing.assert_array_equal(out[:-1], expected)
            if np.any(out[-1] != 0x7bad) or np.any((expected & 0x7f80) == 0x7f80):
                raise ValueError("Damaged guard or nonfinite output")
        print(fmt, proj, rows, step, modes, flush=True)
        yield dict(format=fmt, projection=proj, modes=modes, rows=rows, column=first, step=step,
                   words=expected.size, sha256=sha256(expected).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("compile", "interpret"))
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mini", type=Path)
    args = parser.parse_args()
    interp = args.action == "interpret"
    if (not __debug__ or triton.__version__ != "3.9.0"
            or os.environ.get("TRITON_INTERPRET") != str(int(interp)) or (args.mini and not interp)):
        parser.error("Require matching Triton 3.9.0 mode, assertions and interpreter-only --mini")
    args.dest.mkdir(parents=True)
    base = sources()["mini"]
    report = dict(device_execution=False, triton=triton.__version__, numpy=np.__version__, action=args.action,
                  scripts={Path(p).name: sha(p) for p in (__file__, candidate.__file__)},
                  sources={}, results=[], probes=[])
    if args.mini:
        identity = checkpoint_identity(args.mini)
        if errors := checkpoint_check(args.mini, hash_weights=True):
            raise ValueError(errors)
        report["checkpoint_sha256"], = [f["sha256"] for f in models()[MINI]["files"]
                                        if f["name"].startswith("model-") and f["name"].endswith(".safetensors")]
    with ExitStack() as stack:
        if interp:
            from fusion_interpret import cast, ti
            stack.enter_context(patch.object(ti.InterpreterBuilder, "cast_impl", cast))
            stack.enter_context(np.errstate(all="ignore"))
        for fmt, modes in MODES.items():
            funcs = {}
            for mode in modes:
                text = previous(base, mode) if mode == "bits" else candidate.generate(base, fmt, mode)
                text = candidate.labelled(text, mode)
                tag = f"{fmt}_{mode}"
                report["sources"][tag] = sha256(text.encode()).hexdigest()
                funcs[mode] = candidate.units(text, args.dest / (tag + ".py"), mode)
                if not interp:
                    report["probes"].append(compile_probe(funcs[mode]["decode"], fmt, mode))
                    for repeat in (8, 1):
                        for rows in ((64,) if mode == "packed16" else (64, 8)):
                            report["results"].append(compile_one(funcs[mode]["grouped"], args.dest, fmt,
                                                                 mode, repeat, rows))
            if interp:
                interpret(funcs, fmt, report, args)
    if args.mini and checkpoint_identity(args.mini) != identity:
        raise ValueError("Mini changed during replay")
    save(args.dest / "report.json", report)


if __name__ == "__main__":
    main()
