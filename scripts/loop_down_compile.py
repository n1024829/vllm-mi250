"""Screen Mini controller kernels offline. Save the gfx90a assembly and IR."""

import argparse
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import save, sha
from prefill_compile import inspect
from scripts import loop_down as study
from scripts.loop_down_ops import _loop_down


def run(site, dest):
    if triton.__version__ != "3.9.0":
        raise ValueError("Expected Triton 3.9.0")
    dest.mkdir(parents=True)
    original = study.control(site)
    rows = {}
    for width in study.WIDTHS:
        for arm in ("control", "tuned", *study.VARIANTS):
            grid, constants, options = study.spec(arm, 1, width)
            fn = _loop_down if arm in study.VARIANTS else original
            sig = dict(X="*bf16", W="*bf16", Y="*bf16")
            attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
            if fn is original:
                if width == 1:
                    constants["T"] = 1
                else:
                    sig["T"] = "i32"
                    if width == 16:
                        attrs[(3,)] = [["tt.divisibility", 16]]
            src = ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs)
            obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=options)
            name = f"t{width}_{arm}"
            stats = inspect(obj, dest / name)
            asm = obj.asm["amdgcn"]
            stats["k_width"] = sorted(set(map(int, re.findall(r"kWidth = (\d+)", obj.asm["ttgir"]))))
            stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", asm)[1])
            stats["loop_waits"] = [
                list(map(int, re.findall(r"vmcnt\((\d+)\)", block)))
                for block in re.split(r"^\.LBB\d+_\d+:", asm, flags=re.M)
                if "Inner Loop Header" in block
            ]
            for key, pattern in (("vm_zero", r"s_waitcnt.*vmcnt\(0\)"), ("lds", "ds_(read|write)"),
                                 ("branches", "s_cbranch"), ("barriers", "s_barrier")):
                stats[key] = len(re.findall(r"^\s*" + pattern, asm, re.M))
            stats["spill"] = any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count",
                                                     "private_segment_fixed_size", "scratch"))
            if stats["instructions"] != ["v_mfma_f32_16x16x16bf16_1k"] or stats["k_width"] != [4]:
                raise ValueError(f"Changed matrix instruction in {name}")
            rows[name] = dict(grid_per_stream=grid, options=options, constants=constants, stats=stats)
            print(name, *(stats[k] for k in ("vgpr_count", "shared", "loads", "vm_zero", "lds",
                                             "branches", "mfma", "spill")), flush=True)
    save(dest / "summary.json", dict(compiler=triton.__version__, target="gfx90a:64", device_execution=False,
                                     source=sha(Path(__file__).with_name("loop_down_ops.py")), kernels=rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site", type=Path)
    cli.add_argument("dest", type=Path)
    run(**vars(cli.parse_args()))
