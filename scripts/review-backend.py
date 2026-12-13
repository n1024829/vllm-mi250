"""Check the staged Mini attention planner with simulated device sizes."""
import argparse
import ast
import math
from pathlib import Path
from types import SimpleNamespace

from cdna2 import stage
from cdna2.compat import check_release
from cdna2.runtime import verified_site


def isolate(path, name, context):
    nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf8"))))
    node, = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name]
    # Only methods from the checked generated backend, with no import-time GPU setup.
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), context)
    return context[name]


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
    check_release(args.source)
    planner(root)
