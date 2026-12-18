"""Compile and interpret Mistral 5 optimized kernels offline, using Mini's oracles."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import triton

from cdna2 import mistral5 as m5, mistral5_launch as launch, mistral5_ops as ops, packed_ops
from cdna2 import mistral5_vocab_ops as head
from cdna2.io import save, sha
from cdna2.models import DATA, MISTRAL5


def cases(model, root, lock):
    # Compile every unique BF16 and MXFP8 linear geometry from authenticated
    # headers, including the draft and the narrow GDP gate projections.
    m5.stage(root, lock, False)
    m5.audit(root, model, lock)
    headers = {}
    for file in lock["shards"]:
        headers.update(json.loads((root/(file+".header")).read_bytes()[8:]))
    dense = set()
    for key, t in headers.items():
        if key.endswith(".weight") and t["dtype"] == "BF16" and len(t["shape"]) == 2:
            n, k = t["shape"]
            if k != 4:
                mode = "trunc_signed" if key.removesuffix(".weight")+".qscale_weight" in headers else "bf16"
                dense.add((n, k, mode))
    for n, k, mode in sorted(dense):
        if mode == "trunc_signed":
            yield ops.prepare_rows, ["*bf16"]*3, dict(K=k, ACT=False, MX=True, B=256)
        for rows in (1, 16, 512):
            for decoder in (mode, "lookup") if mode == "trunc_signed" else (mode,):
                yield projection(m5.schedule(n, k, decoder, rows))
    for split in (1, 2, 4, 8):
        for p in m5.projections(model, split):
            for rows in (1, 16, 512):
                yield projection(m5.schedule(p.n, p.k, "packed", rows, experts=p.experts, repeat=p.repeat))
            yield ops.prepare_rows, ["*bf16"]*3, dict(K=p.k, ACT=p.repeat == 1, MX=True, B=256)
    # Shared and dense FFNs use a different BF16 clamp table from routed experts.
    for n, k, mode in sorted(dense):
        if n == model["config"]["dim"] and k in (m5.projections(model)[0].n, 4*n):
            yield ops.prepare_rows, ["*bf16"]*3, dict(K=k, ACT=True, MX=mode != "bf16", B=256)
    p = m5.projections(model)[0]
    yield ops.combine, ["*bf16", "*fp32", "*bf16"], dict(H=p.k, B=256)
    for tp in (1, 2, 4, 8):
        v = model["config"]["vocab_size"]//tp
        for bn in (8, 16, 32):
            for bk in (64, 128):
                yield head.vocab_tile, ["*bf16", "*bf16", "*fp32", "*i32", "i32"], dict(
                    K=model["config"]["dim"], V=v, BN=bn, BK=bk)
            n = v//bn
            while n > 1:
                yield head.merge, ["*fp32", "*i32"]*2, dict(N=n, B=256)
                n = (n+255)//256
        if tp > 1:
            yield head.merge, ["*fp32", "*i32"]*2, dict(N=tp, B=256)
    for width in (1, 2, 4):
        g = model["config"]["gdp"]
        yield ops.delta, ["*bf16"]*3 + ["*fp32"]*4 + ["*bf16"], dict(
            HEADS=g["n_v_heads"], D=g["qk_head_dim"], DV=g["v_head_dim"], WIDTH=width, B=8)


def projection(params):
    dense = params["MODE"] == "bf16"
    types = ["*bf16", "*bf16" if dense else "*u8", "*u8", "*i32"]
    if "BM" in params:
        return ops.prefill, types + ["*i32", "*i32", "*bf16", "i32"], params
    return ops.gemv, types + ["*bf16"], params


def compile_all(model, root, lock):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from fusion_compile import inspect
    report, seen = [], set()
    with tempfile.TemporaryDirectory() as temp:
        for fn, types, params in cases(model, root, lock):
            name = fn.fn.__name__
            key = name, tuple(params.items())
            if key in seen:
                continue
            seen.add(key)
            print(name, params, flush=True)
            sig = dict(zip((a for a in fn.arg_names if a not in params), types, strict=True))
            attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types) if t.startswith("*")}
            source = ASTSource(fn, signature=sig, constexprs=params, attrs=attrs)
            options = launch.OPTIONS
            obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=options)
            stats = inspect(obj, Path(temp)/name, name)
            stats["mfma"] = obj.asm["amdgcn"].count("v_mfma_")
            if name == "prefill" and not stats["mfma"]:
                raise ValueError("Missing MFMA")
            if any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size",
                                      "scratch_ops")):
                raise ValueError(f"Scratch or spills in {name} {params}: {stats}")
            report.append(dict(kernel=name, params=params, options=options, stats=stats))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile", "interpret"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, default=Path("staging/mistral5"))
    args = cli.parse_args()
    replay = args.mode == "interpret"
    if (not __debug__ or triton.__version__ != "3.9.0" or args.output.exists()
            or os.environ.get("TRITON_INTERPRET") != str(int(replay))):
        cli.error("Require assertions, Triton 3.9.0, matching interpreter mode and fresh output")
    report = dict(mode=args.mode, device_execution=False, triton=triton.__version__, numpy=np.__version__,
                  sources={Path(p).name: sha(p) for p in (__file__, m5.__file__, launch.__file__, ops.__file__,
                                                         packed_ops.__file__, head.__file__)},
                  locks={n: sha(DATA/f"mistral5-{n}.lock.json") for n in MISTRAL5})
    for helper in ("mistral5_opt_interpret", "fusion_compile", "fusion_interpret", "prefill_interpret",
                   "expert_candidates", "packed_check", "fusion_reference"):
        path = Path(__file__).with_name(helper+".py")
        report["sources"][path.name] = sha(path)
    if replay:
        from mistral5_opt_interpret import interpret
        report.update(interpret(args.root))
    else:
        for name in ("nano", "flash"):
            model, lock = m5.fixture(name)
            report[name] = compile_all(model, args.root/name, lock)
    save(args.output, report)


if __name__ == "__main__":
    main()
