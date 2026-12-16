"""Compile and differentially replay the exact two staged Mini convolution paths."""
import argparse
import ast
import importlib
import os
from pathlib import Path

from cdna2.io import save, sha
from cdna2.models import checkpoint_check
from scripts.conv_tail_stage import prepare
from scripts.mini_kv_stage import kernel_source


def load(site, dest):
    src = (site / "cdna2_inkling/ops/sconv.py").read_text(encoding="utf8")
    fn, = [x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "_sconv_kernel"]
    code = kernel_source(site) + "\n@triton.jit\n" + ast.get_source_segment(src, fn) + "\n"
    dest.write_text(code, encoding="utf8", newline="\n")
    ns = dict(__name__="tail_" + dest.stem)
    exec(compile(code, str(dest.resolve()), "exec"), ns)
    return ns


def compile_gpu(ns, dest):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from prefill_compile import inspect
    from mini_kv_fused import compile_objects

    objects = compile_objects(ns, dest, control=True)
    f = ns["_sconv_kernel"]
    for bt, bc in ((1, 1024), (2, 512), (4, 256)):
        for off in (256, 544):
            for residual in (False, True):
                cfg = dict(W=4, OFF=off, WS=288, H=8, HAS_RES=residual, HAS_ADDEND=residual,
                           BT=bt, BLOCK_C=bc, SKIP_IDLE_CACHE=bt == 4)
                if not residual:
                    cfg.update(res_ptr=None, addend_ptr=None)
                types = ["*bf16"]*(6 if residual else 4) + ["*i64", "*i32", "*i64", "*i32", "*i32"]
                types += ["i32"]*10 + ["fp32"]
                sig = dict(zip((x for x in f.arg_names if x not in cfg), types, strict=True))
                attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(f.arg_names)
                         if sig.get(name) == "*bf16"}
                src = ASTSource(f, signature=sig, constexprs=cfg, attrs=attrs)
                obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                                     options=dict(num_warps=4, enable_fp_fusion=False))
                key = f"conv_{bt}_{off}_{int(residual)}"
                objects[key] = dict(stats=inspect(obj, dest/key), sha256=sha(dest / (key+".hsaco")))
    for name, row in objects.items():
        stats = row["stats"]
        if not name.startswith("reader_") and any(stats[key] for key in
                ("scratch", "vgpr_spill_count", "private_segment_fixed_size")):
            raise ValueError(f"Spills in {name}")
    return objects


def replay(ns, dense, checkpoint):
    import numpy as np
    from scripts.mini_kv_replay import bf_words, address, inputs, weights, Buffer
    from scripts.mini_kv_probe import geometry

    p = importlib.import_module("parity-interpret")
    if checkpoint and checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError("Invalid Mini checkpoint")
    rng = np.random.default_rng(713)
    cases = []

    def one(parts, prefix, dynamic=None, offset=256, residual=False):
        length = sum(parts)
        pages = (length+7)//8
        permutation = rng.permutation(pages).astype(np.int32)+1
        pos = np.arange(length, dtype=np.int64)
        kv_pages = (length+31)//32
        x, w, dyn = inputs(rng, length, p, dynamic) if dynamic else (None, None, None)
        if not dynamic:
            static = p.bf(rng.standard_normal((length, 2304), dtype=np.float32)).a
            taps = p.bf(rng.standard_normal((2304, 4), dtype=np.float32))
        def run(module, sparse):
            cache = np.full((pages+2, 8, 8, 1024), 0x4242, np.uint16)
            table = permutation.copy()
            output = np.full((kv_pages+2, 8, 32, 256) if dynamic else (length, 2304), 0x4242, np.uint16)
            lo = 0
            for n in parts:
                hi = lo+n
                if sparse:
                    # Already allocated pages stay live across a partial chunk.
                    for j in range((lo+7)//8, max(0, hi-4)//8):
                        if not prefix or j%4 != 3:
                            table[j] = 0
                sl = slice(lo, hi)
                positions = Buffer(pos[sl])
                conv_slots = Buffer(table[pos[sl]//8]*8 + pos[sl]%8)
                zero = p.buf(np.zeros(n, np.int32))
                if dynamic:
                    module["_attn_prologue_kernel"][((n+3)//4, 8, 2)](
                        *(bf_words(t.a[sl]) for t in x), *w, *(bf_words(t.a[sl]) for t in dyn),
                        bf_words(cache), address(output, 0), address(output, 128),
                        Buffer(pos[sl]+32), positions, zero, conv_slots, Buffer(table), zero,
                        n, 1024, 1024, 1024, 1, 32, 32, 8*8*1024, 8*1024, 1024,
                        8*32*256, 256, 32*256, 32, pages, pages, 8,
                        1/3, 22.627416997969522, 1e-6, 1e-6,
                        *([x[0]] * 8), p.buf([0, n]), p.buf([hi]), 3072, 384, 8.0,
                        W=4, D=128, DYNAMIC=True, BT=4, HQ=24, D_REL=16, E=1024, SHIFT_W=1536,
                        HAS_TAU=True, BLOCK_HQ=32, BLOCK_E=256, QR_TOKENS=1)
                else:
                    bt, bc = (1, 1024) if n <= 8 else ((4, 256) if n > 256 else (2, 512))
                    value = bf_words(static[sl])
                    module["_sconv_kernel"][((n+bt-1)//bt, (2304+bc-1)//bc)](
                        value, bf_words(cache), taps, bf_words(output[sl]),
                        value if residual else None, value if residual else None,
                        positions, zero, conv_slots, Buffer(table), zero,
                        n, 2304, 65536, 8192, 1024, 4, 1, pages, pages, 8, 5**-0.5,
                        W=4, OFF=offset, WS=288, H=8, HAS_RES=residual, HAS_ADDEND=residual,
                        BT=bt, BLOCK_C=bc, SKIP_IDLE_CACHE=n > 256)
                lo = hi
            if not (cache[0] == 0x4242).all():
                raise BufferError("Wrote the null page")
            assert (cache[-1] == 0x4242).all()
            assert (cache[permutation[table == 0]] == 0x4242).all()
            return output, cache, table
        expected, state, _ = run(dense, False)
        actual, sparse, table = run(ns, True)
        assert (table == 0).any() and (actual != 0x4242).any()
        assert expected.tobytes() == actual.tobytes()
        live = (actual[1:kv_pages+1].transpose(0, 2, 1, 3).reshape(-1, 2048)[:length]
                if dynamic else actual)
        assert np.isfinite((live.astype(np.uint32) << 16).view(np.float32)).all()
        assert all((row != 0x4242).any() for row in live)
        if dynamic:
            assert (actual[[0, -1]] == 0x4242).all()
        assert state[table].tobytes() == sparse[table].tobytes()
        cases.append(dict(parts=parts, prefix=prefix, dynamic=bool(dynamic), residual=residual,
                          null_pages=int((table == 0).sum()), words=length*(2048 if dynamic else 2304)))

    # The interpreter evaluates both branches of tl.where for padded rows.
    # Check every live BF16 output for finiteness after the masked stores.
    with p.shim, np.errstate(invalid="ignore", divide="ignore"):
        assert p.tiny_dot() == 16 and p.round_check() == p.rounding_expected
        for prefix in (False, True):
            for off in (256, 544):
                for parts in ([17, 47, 3], [257, 31, 1]):
                    one(parts, prefix, offset=off, residual=off == 544)
        if checkpoint:
            for layer, visit in geometry(1)["visits"]:
                one([17, 32, 2], bool(len(cases)%2), weights(checkpoint, layer))
                cases[-1].update(layer=layer, visit=visit)
        # The control must touch the null page if given sparse slots.
        try:
            ns = dense
            one([65, 1], False)
        except BufferError as exc:
            assert str(exc) == "Wrote the null page"
            pass
        else:
            raise ValueError("Null-page negative control passed")
    return cases


def run(builds, dest, checkpoint):
    import triton
    if triton.__version__ != "3.9.0" or not __debug__:
        raise ValueError("Use Triton 3.9.0 with assertions")
    identity = prepare(builds)
    dest.mkdir(parents=True)
    modules = {key: load(builds / key / "site", dest/(key+".py")) for key in identity}
    result = dict(device_execution=False, sites=identity, triton=triton.__version__, harness=sha(__file__),
                  kernels={key: sha(dest/(key+".py")) for key in identity})
    if os.getenv("TRITON_INTERPRET") == "1":
        result["cases"] = replay(modules["tail"], modules["control"], checkpoint)
        print(len(result["cases"]), "cases", sum(x["words"] for x in result["cases"]), "output words")
    else:
        result["objects"] = compile_gpu(modules["tail"], dest)
        (dest / "control").mkdir()
        controls = compile_gpu(modules["control"], dest / "control")
        result["control"] = controls
        # The shared compilation harness also emits six unchanged attention
        # readers. They have pre-existing spills, so compare machine text.
        for key, row in controls.items():
            same = result["objects"][key]["stats"]["text_sha256"] == row["stats"]["text_sha256"]
            if same != key.startswith("reader_"):
                raise ValueError(f"Unexpected machine code comparison for {key}")
            delta = result["objects"][key]["stats"]["sgpr_spill_count"] - row["stats"]["sgpr_spill_count"]
            if delta:
                print(key, "change in scalar spills", delta)
        print(len(result["objects"]), "gfx90a objects")
    save(dest / "summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    run(args.builds, args.dest, args.checkpoint)
