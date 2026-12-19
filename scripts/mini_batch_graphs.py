"""Exercise pinned vLLM graph-size resolution without importing torch or allocating a device."""
import argparse
import ast
import bisect
import json
from pathlib import Path
from types import SimpleNamespace as NS

from cdna2.io import save
from scripts import mini_batch_sites as sites, mini_width_schedule as pinned
from scripts.dspark_pair import require


def resolve(root, api, argv):
    def option(key):
        return json.loads(argv[argv.index(key)+1])
    spec = option("--speculative-config")
    _, graph = pinned.dimensions(api, spec, 4)
    sizes = option("--compilation-config")
    require(sizes.pop("cudagraph_mode") == "FULL_DECODE_ONLY" and sizes.pop("mode") == 0,
            "Unexpected compilation mode")
    mode = NS(mixed_mode=lambda: 0)
    defaults = NS(max_prefill_tokens=None, max_decode_requests=None, max_decode_tokens=None, legacy_max_tokens=512)
    comp = NS(cudagraph_mode=mode, max_prefill_cudagraph_capture_tokens=None,
              max_decode_cudagraph_capture_requests=None, max_decode_cudagraph_capture_tokens=None,
              max_cudagraph_capture_size=None, post_init_cudagraph_sizes=lambda: None)
    for name in ("cudagraph_capture_sizes", "decode_cudagraph_capture_request_sizes",
                 "prefill_cudagraph_capture_token_sizes"):
        setattr(comp, name, sizes.pop(name, None))
    require(not sizes, "Unmodelled graph options")
    tree = ast.parse("from __future__ import annotations")
    functions = ("decode_cudagraph_capture_shapes", "decode_cudagraph_capture_max_tokens")
    source = ast.parse((root/"vllm/config/compilation.py").read_bytes())
    tree.body.extend(f for f in source.body if isinstance(f, ast.FunctionDef) and f.name in functions)
    tree.body.extend(pinned.method(root, "config/vllm.py", "VllmConfig", name)
                     for name in ("_set_cudagraph_sizes", "_split_cudagraph_capture_sizes"))
    env = dict(bisect=bisect, CUDAGraphMode=NS(NONE=0), CUDAGraphCaptureDefaults=lambda: defaults,
               current_platform=NS(get_cudagraph_capture_defaults=lambda cfg: defaults),
               logger=NS(warning_once=lambda *a: None), cdiv=lambda n, d: (n+d-1)//d)
    exec(compile(tree, "<pinned graph sizes>", "exec"), env)
    cfg = NS(compilation_config=comp, model_config=NS(enforce_eager=False), uniform_decode_query_len=8,
             scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=512), performance_mode="balanced",
             get_decode_cudagraph_query_lens=lambda q: graph, get_draft_decode_cudagraph_request_sizes=lambda: [],
             speculative_config=NS(enable_adaptive_verification=False))
    cfg._split_cudagraph_capture_sizes = lambda *a: env["_split_cudagraph_capture_sizes"](cfg, *a)
    env["_set_cudagraph_sizes"](cfg)
    cap = env[functions[1]](comp)
    def rows(lens):
        pairs = env[functions[0]](comp.decode_cudagraph_capture_request_sizes, lens, cap)
        return sorted(n*q for n, q in pairs)
    return dict(cap=cap, target=rows(graph), draft=rows({8: 4}))


def check(root, builds):
    api = pinned.upstream(root)
    identities = sites.prepare(builds)
    result = {}
    for arm in identities:
        argv = sites.settings(builds, identities, arm)["argv"]
        record = resolve(root, api, argv)
        require(record["target"] == sorted(sites.widths(arm)) and record["draft"] == list(sites.DRAFT_ROWS),
                "Incomplete capture sizes")
        if arm != "bf16":
            # Negative control with the original request-count grid.
            old = sites.settings(builds, identities, "bf16")["argv"]
            argv[argv.index("--compilation-config")+1] = old[old.index("--compilation-config")+1]
            record["split_grid"] = resolve(root, api, argv)
            require(record["split_grid"]["draft"] == [8, 16], "Review changed split-grid cap")
        result[arm] = record
    return dict(builds=identities, vllm_python_sha256=api.fingerprint, graphs=result, device_execution=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "builds", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report = check(args.root, args.builds)
    save(args.out, report)
    print(report["graphs"])
