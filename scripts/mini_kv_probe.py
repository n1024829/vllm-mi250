"""CPU-only Mini full-attention INT8 KV experiment. No model or vLLM runtime."""
import argparse
import ast
import hashlib
from importlib import import_module
import os
from pathlib import Path
import re

from cdna2.backend import MINI_PARITY
from cdna2.io import digest, read, save, sha
from cdna2.models import DATA, MINI, models
from cdna2.numerics import visits


def geometry(tokens):
    """Logical payload only. Each visit owns a distinct cache across loop passes."""
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("Expected a positive integer history length")
    cfg = models()[MINI]["config"]["text_config"]
    full = [(i, p) for i, p in visits(cfg) if i not in cfg["local_layer_ids"]]
    heads, dim = cfg["num_key_value_heads"], cfg["head_dim"]
    if (cfg["num_attention_heads"], heads, dim, len(full)) != (24, 8, 128, 8):
        raise ValueError("Review Mini full-attention geometry")
    rows = tokens * len(full) * heads * 2
    return dict(tokens=tokens, visits=full, bf16_bytes=rows * dim * 2,
                int8_bytes=rows * dim, fp32_scale_bytes=rows * 4)


def source():
    """Derive a separate reader from the locked parity kernel, leaving the plugin alone."""
    module = (MINI_PARITY / "ops/attention.py").read_text(encoding="utf8")
    if digest(module) != read(DATA / "backend.lock.json")["mini-parity"]["ops/attention.py"]:
        raise ValueError("Review changed parity attention")
    lines = module.splitlines(keepends=True)
    names = ("_sigmoid", "_split_combine_kernel", "_rel_attention_kernel")
    funcs = {f.name: "".join(lines[f.decorator_list[0].lineno - 1:f.end_lineno])
             for f in ast.parse(module).body if isinstance(f, ast.FunctionDef) and f.name in names}
    body = funcs["_rel_attention_kernel"].replace("def _rel_attention_kernel(", "def _int8_attention(")
    body = body.replace("    Bias,", "    KScale,\n    VScale,\n    Bias,")
    body = body.replace("    BLOCK_M: tl.constexpr", """    tl.static_assert(WINDOW == -1 and not DRAFT and SPLIT)
    tl.static_assert(GROUP == 3 and D == 128)
    BLOCK_M: tl.constexpr""")
    # The probe uses dense [page, slot, head] scale planes and 128-byte heads.
    for side, anchor in (("k", "s = tl.dot(q,"), ("v", "acc = acc * alpha")):
        line = "        " + anchor
        if body.count(line) != 1:
            raise ValueError("Review parity dot products")
        body = body.replace(line, f"""        scale_row = (page * PAGE + slot) * 8 + kv_head
        scale = tl.load({side.upper()}Scale + scale_row, key_valid, other=0.0)
        {side} = ({side}.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
""" + line)
    return ("# SPDX-License-Identifier: Apache-2.0\n# Modified for the offline Mini INT8 experiment.\n"
            "import triton\nimport triton.language as tl\n\n"
            + "\n".join([*(funcs[n] for n in names), body]))


def params(page, block_q):
    return dict(GROUP=3, D=128, PAGE=page, E_PAD=1280, WINDOW=-1, DRAFT=False,
                SPLIT=True, BLOCK_Q=block_q, BLOCK_H=4, BLOCK_N=64)


def offline_compile(ns, dest):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from prefill_compile import inspect

    rows = {}
    for page in (16, 64):
        for name, cache in (("_rel_attention_kernel", ["*bf16"] * 2),
                            ("_int8_attention", ["*i8", "*i8", "*fp32", "*fp32"])):
            fn = ns[name]
            args = ["*bf16", *cache, "*bf16", "*fp32", "*fp32", "*i32", "*i32", "*i32",
                    "fp32", *(["i32"] * 16)]
            for block_q, aligned in ((16, False), (16, True), (4, False), (4, True)):
                const = params(page, block_q)
                sig = dict(zip((k for k in fn.arg_names if k not in const), args, strict=True))
                # Leading dimensions of the dense tensors are multiples of 16.
                # The LSE and page-table strides depend on sequence length.
                attrs = {(i,): [["tt.divisibility", 16]] for i, (key, t) in enumerate(sig.items())
                         if t.startswith("*") or (aligned and key.startswith("stride_")
                                                  and key not in ("stride_lh", "stride_table"))}
                src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
                obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                                     options=dict(num_warps=4, num_stages=1, enable_fp_fusion=True))
                label = f"{name}_{page}_q{block_q}" + ("_aligned" if aligned else "_generic")
                stats = inspect(obj, dest / label)
                stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", obj.asm["amdgcn"])[1])
                if stats["dots"] != 2 or not stats["mfma"] or any("bf16" not in x for x in stats["instructions"]):
                    raise ValueError(f"Check BF16 matrix operations in {label}")
                rows[label] = stats
    return rows


def replay(ns):
    import numpy as np
    from dspark_interpret import Buffer

    parity = import_module("parity-interpret")
    bf, restore, buf = parity.bf, parity.restore, parity.buf

    def case(page, length, n):
        rng = np.random.default_rng(901 + length)
        pages = (length + page - 1) // page
        # Page zero is a guard. Fill unused scales with NaN to expose stray reads.
        table = np.random.default_rng(503 + page).permutation(pages) + 1
        pos = np.arange(length)
        slots = table[pos // page] * page + pos % page
        shape = ((pages + 1) * page, 8, 128)

        def cache(amplitude):
            raw = rng.normal(size=(length, 8, 128)) * amplitude
            raw[0, 0] = 0
            # Exercise signed half steps without inserting an enormous attention logit.
            raw[0, 1, :5] = np.array([127, 0.5, -0.5, -127, 1.5]) / 16
            raw[0, 2] *= 1e-8
            x = restore(bf(raw))
            scale = np.maximum(np.abs(x).max(axis=-1) / 127, np.float32(1e-6))
            t = x * (1 / scale[..., None])
            code = np.copysign(np.floor(np.abs(t) + 0.5), t).clip(-127, 127).astype(np.int8)
            assert code[0, 1, :5].tolist() == [127, 1, -1, -127, 2]
            assert not code[0, (0, 2)].any()
            original, decoded = (np.zeros(shape, np.float32) for _ in range(2))
            # BF16 controls read in logical order, independently of the INT8 scatter.
            original[:length] = x
            decoded[:length] = code.astype(np.float32) * scale[..., None]
            data = np.full(shape, -128, np.int8)
            scales = np.full(shape[:2], np.nan, np.float32)
            data[slots], scales[slots] = code, scale
            return bf(original), bf(decoded), Buffer(data), Buffer(scales)

        k, v = cache(0.25), cache(1.0)
        q, gate = (bf(rng.normal(size=(n, 24, 128))) for _ in range(2))
        sink = bf(rng.normal(size=(n, 24)))
        bias = bf(rng.normal(size=(n, 24, 1280)) * 0.1)
        cu = buf([0, n])
        tiles = (length + 63) // 64

        original, decoded, packed = range(3)

        def launch(kind, splits, *, swap=False, block_q=16):
            parts = Buffer(np.zeros((tiles, n, 24, 128), np.float32))
            mass = Buffer(np.full((24, tiles, n), -np.inf, np.float32))
            out = bf(np.zeros((n, 24, 128)))
            reader = ns["_int8_attention" if kind == packed else "_rel_attention_kernel"]
            args = [k[kind], v[kind]]
            if kind == packed:
                args.extend([v[3], k[3]] if swap else [k[3], v[3]])
            mapping = table if kind == packed else np.arange(pages)
            strides = (page * 1024, 1024, 128)
            reader[(((n + block_q - 1) // block_q) * splits, 8, 1)](
                q, *args, bias, parts, mass, buf(mapping), buf([length]), cu,
                1.4426950408889634 / 128**0.5, splits, n, 3072, 128, *strides, *strides,
                24 * 1280, 1280, 3072, 128, tiles * n, pages, **params(page, block_q))
            ns["_split_combine_kernel"][(n, 24)](
                parts, mass, gate, sink, out, cu, 1, tiles, n, tiles * n, 3072, 24,
                H=24, D=128, GATED=True, BLOCK_S=64)
            assert np.isfinite(restore(out)).all() and np.isfinite(mass.a[:, 0]).all()
            return parts.a, mass.a, out.a

        baseline = launch(original, 1)
        expected = launch(decoded, 1)
        actual = launch(packed, 3)
        for a, b in zip(expected, actual, strict=True):
            assert a.tobytes() == b.tobytes(), (page, length, n)
        if n == 1:
            # Smaller query tiles target ordinary decode only. Check both dtypes.
            for kind, ref in ((original, baseline), (packed, expected)):
                small = launch(kind, 3, block_q=4)
                for a, b in zip(ref, small, strict=True):
                    assert a.tobytes() == b.tobytes(), (page, length, kind)
        if length == 65:
            assert launch(packed, 3, swap=True)[-1].tobytes() != expected[-1].tobytes()
        # Separately measure the loss induced by encoding, even when the reader is exact.
        delta = restore(Buffer(actual[-1])) - restore(Buffer(baseline[-1]))
        return dict(page=page, length=length, queries=n, words=delta.size,
                    output_sha256=hashlib.sha256(actual[-1].tobytes()).hexdigest(),
                    changed=int(np.count_nonzero(delta)), max_abs=float(np.abs(delta).max()),
                    rms=float(np.sqrt(np.mean(delta ** 2))))

    with parity.shim:
        assert parity.tiny_dot() == 16 and parity.round_check() == parity.rounding_expected
        rows = []
        for length, n in ((1, 1), (63, 1), (64, 1), (65, 1), (129, 17), (2049, 1)):
            pair = [case(page, length, n) for page in (16, 64)]
            assert pair[0]["output_sha256"] == pair[1]["output_sha256"]
            rows.extend(pair)
            print("Matched both page sizes", length, n, flush=True)
    assert parity.tiny_dot() == parity.native and all(row["changed"] for row in rows)
    return rows


if __name__ == "__main__":
    import triton

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    if not __debug__ or triton.__version__ != "3.9.0":
        raise ValueError("Use Triton 3.9.0 with assertions enabled")
    args.dest.mkdir(parents=True)
    path = args.dest / "attention_probe.py"
    code = source()
    path.write_text(code, encoding="utf8")
    ns = dict(__name__="attention_probe")
    exec(compile(code, str(path.resolve()), "exec"), ns)
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    report = dict(device_execution=False, synthetic=True, triton=triton.__version__,
                  script_sha256=sha(__file__), source_sha256=sha(path), history=geometry(262144))
    if interpret:
        report["cases"] = replay(ns)
    else:
        report["gfx90a"] = offline_compile(ns, args.dest)
    save(args.dest / "summary.json", report)
