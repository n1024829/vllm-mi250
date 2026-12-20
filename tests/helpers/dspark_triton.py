"""Offline DSpark compiler helpers. Each probe owns its launch options and report format."""
import re

from cdna2.io import sha


PREPARE = "_prepare_dflash_inputs_kernel"
# Thirteen output pointers, ten input pointers and eleven runtime scalars.
PREPARE_ARGS = (
    ["*i32", "*i64", "*i1", "*i32", "*i32"] + ["*i64"] * 6 + ["*fp32", "*i64"]
    + ["*i64"] + ["*i32"] * 6 + ["*fp32", "*i64", "*i32"] + ["i32"] * 11
)


def prepare_constants(*, sample_from_anchor):
    return dict(SAMPLE_FROM_ANCHOR=sample_from_anchor, PAD_SLOT_ID=-1, CP_SIZE=1,
                CP_INTERLEAVE=1, BLOCK_SIZE=128, NUM_PAD_PROGRAMS=32)


def compile_kernel(fn, args, constants, options):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    dynamic = [key for key in fn.arg_names if key not in constants]
    if len(dynamic) != len(args) or not constants.keys() <= set(fn.arg_names):
        raise ValueError(f"Check signature {fn.__name__}: {fn.arg_names}")
    signature = dict(zip(dynamic, args, strict=True))
    target = GPUTarget("hip", "gfx90a", 64)
    source = ASTSource(fn=fn, signature=signature, constexprs=constants)
    obj = triton.compile(source, target=target, options=options)
    blob, asm = obj.asm["hsaco"], obj.asm["amdgcn"]
    if obj.metadata.target != target or "gfx90a" not in asm or not blob.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("Expected a gfx90a little-endian ELF64 code object")
    return signature, blob, asm


def save_object(path, blob, asm):
    stats = {}
    for field in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
        match = re.search(r"\." + field + r":\s+(\d+)", asm)
        if not match:
            raise ValueError(f"Missing AMD register statistic {field}")
        stats[field] = int(match[1])
    path.write_bytes(blob)
    return sha(path), stats
