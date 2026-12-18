"""Compile Mistral 5 expert projections offline or replay real full-K rows in Triton."""
import argparse
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton

from cdna2 import mistral5, packed, packed_ops
from cdna2.backend import stock_sources
from cdna2.io import save, sha
from cdna2.models import DATA, MISTRAL5
from expert_loader_replay import compile_projection, kernel
from packed_check import check_case, exhaustive

SCHEDULES = ("direct", "lookup", "packed")


def compile_all(model):
    results = []
    for split in (1, 2, 4, 8):
        for p in mistral5.projections(model, split):
            for aligned in (True, False):
                for variant in SCHEDULES if aligned else ("direct",):
                    params = p.schedule(variant, aligned=aligned)
                    case = compile_projection(packed_ops.grouped_mm, params, aligned=aligned)
                    if any(case["stats"][k] for k in ("vgpr_spill_count", "sgpr_spill_count",
                                                       "private_segment_fixed_size", "scratch_ops")):
                        raise ValueError(f"Review scratch or spills for {params}")
                    results.append(dict(split=split, **case))
    return results


def interpret(root, lock, model, quantizer):
    mistral5.stage(root, lock, True)
    rng = np.random.default_rng(512)
    results = []
    last = model["config"]["hybrid_layer_pattern"].rindex("E") - 1
    for layer, experts in (("layers.5", lock["experts"]), (f"layers.{last}", [511]), ("mtp_layers.0", [511])):
        for i, full in enumerate(mistral5.projections(model), 1):
            p = packed.Projection("mxfp4", len(experts), 32, full.k, full.repeat)

            def rows(suffix, shape):
                return np.stack([np.fromfile(root/"sample"/f"{layer}.experts.{e}.w{i}.{suffix}.bin",
                                             np.uint8, count=np.prod(shape[1:])) for e in experts]).reshape(shape)

            bank = rows("weight", p.weight_shape), rows("weight_scale", p.scale_shape), None, None
            ids = np.arange(10, dtype=np.int32)[::-1].copy()
            ids[ids >= len(experts)] = -1
            case = check_case(rng, quantizer, p, ids, bank, schedules=SCHEDULES, mx_activations=True)
            results.append(dict(layer=layer, part=i, **case))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile", "interpret"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, default=Path("staging/mistral5"))
    args = cli.parse_args()
    replay = args.mode == "interpret"
    if (not __debug__ or triton.__version__ != "3.9.0" or args.output.exists()
            or os.environ.get("TRITON_INTERPRET") != str(int(replay))):
        cli.error("Use Triton 3.9.0, assertions, a fresh output and matching TRITON_INTERPRET")
    report = dict(mode=args.mode, device_execution=False, triton=triton.__version__, numpy=np.__version__,
                  sources={Path(m.__file__).name: sha(m.__file__) for m in (mistral5, packed, packed_ops)},
                  locks={n: sha(DATA/f"mistral5-{n}.lock.json") for n in MISTRAL5})
    for name in ("mistral5_check", "packed_check", "expert_loader_replay", "fusion_reference",
                 "fusion_interpret", "fusion_compile", "prefill_interpret"):
        path = Path(__file__).with_name(name+".py")
        report["sources"][path.name] = sha(path)
    if replay:
        from fusion_interpret import cast, ti
        from prefill_interpret import dot
        with (tempfile.TemporaryDirectory() as temp, patch.object(ti.InterpreterBuilder, "cast_impl", cast),
              patch.object(ti.InterpreterBuilder, "create_dot", dot), np.errstate(all="ignore")):
            quantizer = kernel(stock_sources()["ops/cdna2.py"], Path(temp)/"quantizer.py", "_quantize_rows")
            report["exhaustive"] = [exhaustive("mxfp4", v) for v in SCHEDULES]
            for name in MISTRAL5:
                model, lock = mistral5.fixture(name)
                report[name] = interpret(args.root/name, lock, model, quantizer)
    else:
        for name in MISTRAL5:
            report[name] = compile_all(mistral5.fixture(name)[0])
    save(args.output, report)


if __name__ == "__main__":
    main()
