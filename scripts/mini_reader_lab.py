"""Reconstruct #146 outside dispatch. Only sources with the recorded digests are executable."""

import ast
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np

from vllm_cdna2.catalog import DATA

INPUTS = {
    "attention.py": "8e391757ac6ace1a61cba91e593ff1a6a58227ad86f254f61979e5419e3c248b",
    "mini_reader_build.py": "a730ac6c8fbb0cf9702b9b26075b7e246b888dc4085ef2ed64cf94f654499129",
    "mini_reader_replay.py": "fbfceb8f06bb17907bd5055db39e5e439cfbcf6963bd4fd83a2ccdc43e082e3b",
}
ARMS = ("control", "q8", "kq16", "kq16_fma")
STAGES = ("dot", "bias", "valid", "score", "peak", "p", "sum", "rounded", "pv")


def load(root):
    for name, digest in INPUTS.items():
        path = root / name if name == "attention.py" else Path(__file__).with_name(name)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unverified {name}")
        if name == "attention.py":
            archived = raw.decode()

    from scripts import mini_reader_build, mini_reader_replay

    def functions(src):
        return {f.name: f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)}

    original = functions(archived)
    current = functions((DATA.parent / "kernels/common/attention/parity.py").read_text())
    kernels = {}
    for key in ("_rel_attention_kernel", "_sigmoid", "_split_combine_kernel", "_gate_sink_kernel"):
        f = original[key]
        if ast.dump(f) != ast.dump(current[key]):
            raise ValueError(f"Baseline changed in {key}")
        kernels[key] = "\n".join(archived.splitlines()[f.decorator_list[0].lineno - 1 : f.end_lineno]) + "\n"
    return mini_reader_build, mini_reader_replay, kernels


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old}")
    return text.replace(old, new)


def reader(build, source, arm, capture=False):
    base = arm.removesuffix("_fma")
    code, _ = build.reconstruct(source, base, 12)
    dot = "tl.trans(tl.dot(k, tl.trans(q)))" if base.startswith("kq") else "tl.dot(q, tl.trans(k))"
    if arm == "q8_fma":
        code = replace(code, "_reader_q8(", "_reader_q8_fma(")
        code = replace(
            code,
            "s + bias.to(tl.float32) * 1.4426950408889634",
            "tl.fma(bias.to(tl.float32), 1.4426950408889634, s)",
        )
    elif arm != base:
        code = replace(code, f"_reader_{base}(", f"_reader_{arm}(")
        code = replace(code, f"s = {dot} * scale_log2", f"s = {dot}")
        code = replace(
            code,
            "s + bias.to(tl.float32) * 1.4426950408889634",
            "tl.fma(s, scale_log2, bias.to(tl.float32) * 1.4426950408889634)",
        )
    if not capture:
        return code
    # Extra uses of the *scaled* dot can force rounding before the bias add.
    # Save the raw dot instead and reconstruct both orders independently.
    code = replace(code, f"s = {dot}", f"raw = {dot}\n        s = raw")
    code = replace(code, f"_reader_{arm}(", f"_trace_{arm}(\n    Trace,\n    Operands,")
    stores = """
            row = (index * num_tokens + token) * stride_ot + head * D
            col = tl.arange(0, BLOCK_N)
            lanes = row[:, None] * 9 + col[None, :]
            tl.store(Operands + token[:, None] * stride_ot + head[:, None] * D + d[None, :], q, row_valid[:, None] & (index == 0))
            kv = (((req * 3 + index) * 4 + kv_head) * BLOCK_N + col) * 256
            tl.store(Operands + num_tokens * stride_ot + kv[:, None] + d[None, :], k)
            tl.store(Operands + num_tokens * stride_ot + kv[:, None] + D + d[None, :], v)
"""
    for i, value in enumerate(("raw", "bias", "valid", "s", "m_new", "p", "l_i", "p.to(v.dtype)", "acc")):
        ptr, mask = "lanes", "row_valid[:, None]"
        if value in ("m_new", "l_i"):
            ptr, mask = "row * 9", "row_valid"
        if value == "acc":
            ptr = "row[:, None] * 9 + d[None, :]"
        stores += f"            tl.store(Trace + {ptr} + {i} * D, {value}, {mask})\n"
    return replace(code, "index = n_first + i * step", "index = n_first + i * step" + stores)


def adjacent(code, arm):
    """Only for the separate C4 locality experiment. Swap request and split grid axes."""
    code = replace(code, f"_reader_{arm}(", f"_reader_{arm}_near(")
    code = replace(code, "req = tl.program_id(2)", "req = tl.program_id(0)")
    for op in ("%", "//"):
        code = replace(code, f"tl.program_id(0) {op} step", f"tl.program_id(2) {op} step")
    return code


def compile_lab(build, kernels, arms, adjacent_arms=()):
    import linecache

    import triton
    import triton.language as tl

    source = kernels["_rel_attention_kernel"]
    if "kq16" in arms:
        arms = (*arms, "q8_fma")
    code = "\n".join(
        [s for name, s in kernels.items() if name != "_rel_attention_kernel"]
        + [reader(build, source, arm, capture) for arm in arms for capture in (False, True)]
    )
    for arm in adjacent_arms:
        code += "\n" + adjacent(reader(build, source, arm), arm)
    path = f"<mini-{hashlib.sha256(code.encode()).hexdigest()}>"
    linecache.cache[path] = (len(code), None, code.splitlines(True), path)
    ns = dict(triton=triton, tl=tl, __name__="mini_reader_lab")
    exec(compile(code, path, "exec"), ns)
    return ns


def reader_layouts(ttgir):
    """Resolve the score and PV layouts in dot order. Triton assigns aliases per compilation."""
    declarations = re.findall(r"^\s*(#mma\w*) = (#ttg\.amd_mfma<[^\n]+>)$", ttgir, re.M)
    aliases = dict(declarations)
    dots = [line for line in ttgir.splitlines() if " = tt.dot " in line]
    if len(dots) != 2 or len(aliases) != len(declarations):
        raise ValueError("Expected two reader dots and unique MFMA declarations")
    result = []
    for line in dots:
        match = re.search(r"-> tensor<(\d+x\d+xf32), (#mma\w*)>", line)
        if not match or match[2] not in aliases:
            raise ValueError("Unresolved reader MFMA layout")
        result.append((match[1], aliases[match[2]]))
    return result


def metadata(obj):
    asm = obj.asm["amdgcn"]
    fields = (
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "private_segment_fixed_size",
        "group_segment_fixed_size",
        "wavefront_size",
    )
    stats = {k: int(re.search(r"\." + k + r":\s+(\d+)", asm)[1]) for k in fields}
    ops = Counter(re.findall(r"^\s*((?:v_mfma|global_|buffer_|ds_|flat_|v_pk_|s_barrier)\w*)", asm, re.M))
    target = obj.metadata.target
    if (target.backend, target.arch, target.warp_size) != ("hip", "gfx90a", 64):
        raise ValueError("Wrong target")
    return dict(
        **stats,
        name=obj.metadata.name,
        lds=obj.metadata.shared,
        ops=ops,
        layouts=reader_layouts(obj.asm["ttgir"])
        if obj.metadata.name.startswith(("_reader_", "_trace_"))
        else [],
        config={
            k: getattr(obj.metadata, k)
            for k in ("num_warps", "num_stages", "enable_fp_fusion", "matrix_instr_nonkdim", "waves_per_eu")
        },
        sha256=hashlib.sha256(obj.asm["hsaco"]).hexdigest(),
    )


def rounding(dot, bias):
    """FP64 simulates these short FP32 products plus add for the reduced, normal-range fixtures."""
    scale = np.float32(128**-0.5 * np.log2(np.e))
    log2e = np.float32(np.log2(np.e))
    x, y = dot.astype(float) * scale, bias.astype(float) * log2e
    return (x + y.astype("f")).astype("f"), (x.astype("f") + y).astype("f")


def delta(x, y):
    if (
        x.dtype != np.float32
        or x.shape != y.shape
        or x.dtype != y.dtype
        or np.isnan(x).any()
        or np.isnan(y).any()
    ):
        raise ValueError("Invalid comparison")
    if not np.array_equal(np.isneginf(x), np.isneginf(y)) or np.isposinf(x).any() or np.isposinf(y).any():
        raise ValueError("Mask or infinity")
    diff = x.view("u4") != y.view("u4")
    if not diff.any():
        return {}
    first = np.unravel_index(diff.argmax(), x.shape)
    a, b = x[diff], y[diff]
    error = abs(a - b)
    return dict(
        count=len(a),
        first=list(map(int, first)),
        a=float(a[0]),
        b=float(b[0]),
        abs_p50_p99_max=np.percentile(error, [50, 99, 100]).tolist(),
        rel_p99_max=np.percentile(error / np.maximum(abs(a), 1e-6), [99, 100]).tolist(),
    )
