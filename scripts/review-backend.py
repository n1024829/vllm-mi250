"""Run selected verified backend method bodies in isolation with CPU tensor fixtures."""
import argparse
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from cdna2 import layouts, stage
from cdna2.runtime import verified_site


def isolate(path, name, context):
    nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf8"))))
    node, = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name]
    # Only methods from the checked generated backend, with no import-time GPU setup.
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), context)
    return context[name]


def loaders(root, source):
    from cdna2.compat import check_release
    check_release(source)
    replicate = isolate(source/"vllm/model_executor/model_loader/weight_utils.py", "default_weight_loader",
                        {"copy_weight_": lambda dst,src: dst.copy_(src)})
    load = isolate(root / "moe.py", "_load_expert_shard", {})
    total = copies = 0
    for layer in range(48):
        for rank in range(8):
            mapping = layouts.ownership(rank, 8, range(rank*48,rank*48+48))
            for n in [384*2, 384] + ([1,1] if layer<40 else []):
                # Gate rows, bias, then the two replicated NVFP4 denominators.
                source_rows = torch.arange(n).float() + layer
                dst = torch.empty(n)
                replicate(dst,source_rows)
                if not torch.equal(source_rows,dst):
                    raise ValueError("Replication failure")
                copies += 1
            for projection in ("w13", "w2"):
                for field in ("weight", "scale", "amax") if layer < 40 else ("weight", "scale"):
                    # Two channels per expert, with unique global row and layer sentinels.
                    src = torch.arange(384*2).view(384,2) + total*1000
                    dst = torch.empty_like(src[:48])
                    load(SimpleNamespace(ep_rank=rank, num_experts=48), dst, src)
                    for expert, local in mapping.items():
                        if not torch.equal(dst[local], src[expert]):
                            raise ValueError((layer, rank, projection, field, expert))
                    total += 1
    print(copies,"replicated tensor copies")
    print(total, "synthetic expert tensor slices checked, TP8, 40 NVFP4 + 8 MXFP8")


def planner(root):
    path = root/"ops/attention.py"
    ns = {n.targets[0].id: n.value.value for n in ast.parse(path.read_text()).body
          if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)}
    ns.update(triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n-1).bit_length(), cdiv=lambda a,b: math.ceil(a/b)))
    fn = isolate(path, "plan_decode_attention", ns)
    for cus in (104, 110):
        ns["num_compute_units"] = lambda: cus
        for local in (True, False):
            single = fn(local, 1, 1, 24, 8, 1024)
            count = next(i for i in range(2,256) if fn(local,i,1,24,8,1024) != single)
            mixed = fn(local,count,1,24,8,1024)
            if not 0 < mixed < single or fn(local,count,17,24,8,1024) != 0:
                raise ValueError("Unexpected split boundary")
            print("simulated", cus, local, single, count, mixed, "prefill at 17")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site", type=Path)
    cli.add_argument("--source",type=Path,default=Path("staging/vllm-0.35.0"))
    args = cli.parse_args()
    site = args.site
    verified_site(site)
    root = site/"cdna2_inkling"
    stage.check_tree(root, "measured")
    loaders(root, args.source)
    planner(root)
