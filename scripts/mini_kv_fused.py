"""Compile or interpret the isolated Mini KV wheel without importing vLLM."""
import argparse
import os
from pathlib import Path
import re

from cdna2.io import save, sha
from scripts.mini_kv_probe import params
from scripts.mini_kv_stage import kernel_source, prepare


def compile_objects(ns, dest, *, control=False):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from prefill_compile import inspect

    rows = {}

    def emit(label, name, types, const, warps, fusion):
        fn = ns[name]
        sig = dict(zip((k for k in fn.arg_names if k not in const), types, strict=True))
        # Addresses are aligned, but the 264-byte cell has an eight-byte stride
        # alignment and a sliced head group need not start on a 16-byte boundary.
        attrs = {(i,): [["tt.divisibility", 16]] for i, (k, t) in enumerate(sig.items())
                 if (t.startswith("*") and t != "*i8") or k in (
                     "stride_qt", "stride_qh", "stride_bt", "stride_bh", "stride_ot", "stride_oh")}
        if name == "_attn_prologue_kernel":
            attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types) if t.startswith("*bf16")}
        src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
        opts = dict(num_warps=warps, enable_fp_fusion=fusion)
        if fusion:
            opts["num_stages"] = 1
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
        stats = inspect(obj, dest / label)
        stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", obj.asm["amdgcn"])[1])
        if not stats["mfma"] or any("bf16" not in x for x in stats["instructions"]):
            raise ValueError(f"Expected BF16 products in {label}")
        rows[label] = dict(stats=stats, options=opts, constants=const, signature=sig,
                           sha256=sha(dest / (label + ".hsaco")))
        print(label, stats["vgpr_count"], stats["sgpr_spill_count"], stats["occupancy"], flush=True)

    bf, i, j, fp = "*bf16", "*i32", "*i64", "*fp32"
    for kind, data, local in (("bf16", bf, False), ("int8", "*i8", False), ("local", bf, True)):
        if control and kind == "int8":
            continue
        prologue = [bf]*7 + [data, data, j, j, i, j, i, i] + ["i32"]*17 + ["fp32"]*4
        prologue += [bf, bf, bf, bf, fp if not local else "constexpr", bf, bf, bf, i, i,
                     "i32", "i32", "fp32"]
        config = dict(W=4, D=128, DYNAMIC=not local, BT=4, HQ=24, D_REL=16, E=1024, SHIFT_W=1536,
                      HAS_TAU=not local, BLOCK_HQ=32, BLOCK_E=256, QR_TOKENS=1)
        if local:
            config["tau_ptr"] = None
            prologue.remove("constexpr")
        emit(f"prologue_{kind}", "_attn_prologue_kernel", prologue, config, 4, False)
        reader = [bf, data, data, bf, fp, fp, i, i, i, "fp32"] + ["i32"]*16
        for block_q in (4, 16):
            cfg = params(64 if kind == "int8" else 32, block_q)
            if local:
                cfg["WINDOW"] = 1023
            for warps in ((4,) if local else (4, 8)):
                emit(f"reader_{kind}_q{block_q}_w{warps}", "_rel_attention_kernel",
                     reader, cfg, warps, True)
    return rows


def run(builds, dest, checkpoint=None):
    import triton
    if not __debug__ or triton.__version__ != "3.9.0":
        raise ValueError("Expected Triton 3.9.0 and assertions enabled")
    identity = prepare(builds)
    dest.mkdir(parents=True)
    def load(kind, path):
        code = kernel_source(builds / kind / "site")
        path.write_text(code, encoding="utf8", newline="\n")
        ns = dict(__name__="mini_kv_" + kind)
        exec(compile(code, str(path.resolve()), "exec"), ns)
        return ns

    path = dest / "fused.py"
    ns = load("int8", path)
    original = load("control", dest / "control.py")
    result = dict(device_execution=False, builds=identity, triton=triton.__version__,
                  source_sha256=sha(path), control_sha256=sha(dest / "control.py"), script_sha256=sha(__file__))
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        from scripts.mini_kv_replay import replay
        result["replay"] = replay(ns, original, checkpoint)
        result["replay_sha256"] = sha(Path(__file__).with_name("mini_kv_replay.py"))
    else:
        result["objects"] = compile_objects(ns, dest)
        (dest / "control").mkdir()
        controls = compile_objects(original, dest / "control", control=True)
        result["controls"] = controls
        result["same_text"] = {k: v["stats"]["text_sha256"] == result["objects"][k]["stats"]["text_sha256"]
                               for k, v in controls.items()}
        print("Unchanged BF16 machine code", result["same_text"])
    save(dest / "summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    run(args.builds, args.dest, args.checkpoint)
