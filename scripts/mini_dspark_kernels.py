"""CPU-only Triton compilation or cache replay from the two combined wheels."""
import argparse
import os
from pathlib import Path

import triton

from cdna2.io import save, sha
from scripts.mini_dspark_stage import prepare
from scripts.mini_kv_fused import compile_objects
from scripts.mini_kv_stage import kernel_source


def packed(builds, dest):
    from prefill_compile import kernels, inspect
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    paths = [builds/arm/"site/cdna2_inkling/ops/cdna2.py" for arm in ("int8", "bf16")]
    assert sha(paths[0]) == sha(paths[1])
    fn = kernels(builds, "int8")["_packed_mm"]
    rows = {}
    for name, k, repeat in (("w13", 2304, 8), ("w2", 1152, 1)):
        constants = dict(K=k, N=2304, REPEAT=repeat, NV=True, BM=16, BN=32, BK=128, LOADER=2)
        # R is dynamic and divisible by 16 at all four verifier widths.
        types = ["*fp16", "*u8", "*u8", "*fp32", "*fp32", "*fp32", "*i32", "*i32", "*i32", "*bf16", "i32"]
        sig = dict(zip((a for a in fn.arg_names if a not in constants), types, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(types))}
        src = ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                             options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
        stats = inspect(obj, dest/name)
        assert stats["mfma"] and not stats["scratch"]
        rows[name] = dict(constants=constants, stats=stats, sha256=sha(dest/(name+".hsaco")))
    return rows


def run(builds, dest, checkpoint):
    if not __debug__ or triton.__version__ != "3.9.0":
        raise ValueError("Require assertions and Triton 3.9.0")
    result = dict(device_execution=False, triton=triton.__version__, builds=prepare(builds), source=sha(__file__))
    dest.mkdir(parents=True)
    def load(arm):
        path = dest/(arm+".py")
        path.write_text(kernel_source(builds/arm/"site"), encoding="utf8", newline="\n")
        ns = dict(__name__="joint_"+arm)
        exec(compile(path.read_bytes(), str(path.resolve()), "exec"), ns)
        return ns
    mixed, control = load("int8"), load("bf16")
    if os.environ.get("TRITON_INTERPRET") == "1":
        from scripts.mini_kv_replay import replay
        if not checkpoint:
            raise ValueError("Pass the Mini checkpoint for real projection weights")
        result["replay"] = replay(mixed, control, checkpoint)
        assert len(result["replay"]) == 12
    else:
        result["packed"] = packed(builds, dest)
        result["mixed"] = compile_objects(mixed, dest)
        (dest/"control").mkdir()
        result["bf16"] = compile_objects(control, dest/"control", control=True)
        assert len(result["mixed"]) == 13 and len(result["bf16"]) == 8
        assert all(v["stats"]["text_sha256"] == result["mixed"][k]["stats"]["text_sha256"]
                   for k, v in result["bf16"].items())
    save(dest/"summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    run(args.builds, args.output, args.checkpoint)
