"""Replay the pinned vLLM schedule, capture dimensions and async request update on CPU."""
import argparse
import ast
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from cdna2.compat import check_release
from cdna2.io import save
from cdna2.mini_width import ARMS
from cdna2.speculation import spec_args


def method(root, file, owner, name):
    mod = ast.parse((root / "vllm" / file).read_bytes())
    cls, = [c for c in mod.body if isinstance(c, ast.ClassDef) and c.name == owner]
    fn, = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == name]
    return fn


def upstream(root):
    """Load only the pinned CPU helpers, stubbing the async scheduler's parent."""
    if not __debug__:
        raise ValueError("Enable assertions")
    fingerprint = check_release(root)
    path = root / "vllm/v1/spec_decode/dynamic/utils.py"
    utils = ModuleType("vllm.v1.spec_decode.dynamic.utils")
    exec(compile(path.read_bytes(), str(path), "exec"), vars(utils))
    update = method(root, "v1/core/sched/async_scheduler.py", "AsyncScheduler", "_update_after_schedule")
    capture = method(root, "config/vllm.py", "VllmConfig", "get_decode_cudagraph_query_lens")
    tree = ast.parse("""from __future__ import annotations
class Scheduler:
    def _update_after_schedule(self, output): pass
class AsyncScheduler(Scheduler): pass
""")
    tree.body[-1].body = [update]
    tree.body.append(capture)
    env = {}
    exec(compile(tree, "<schedule>", "exec"), env)
    return NS(utils=utils, scheduler=env["AsyncScheduler"], capture=env[capture.name],
              fingerprint=fingerprint)


def dimensions(api, params, slots):
    spec = NS(**json.loads(json.dumps(params)))
    spec.uses_dynamic_speculative_decoding = lambda: hasattr(spec, "num_speculative_tokens_per_batch_size")
    width = spec.num_speculative_tokens
    lookup = (api.utils.build_dynamic_sd_schedule_lookup(spec.num_speculative_tokens_per_batch_size, slots, width)
              if spec.uses_dynamic_speculative_decoding() else [width]*(slots+1))
    cfg = NS(scheduler_config=NS(max_num_seqs=slots), speculative_config=spec, num_speculative_tokens=width)
    with patch.dict(sys.modules, {api.utils.__name__: api.utils}):
        return lookup, api.capture(cfg, width+1)


def run(root):
    api = upstream(root)
    results = {}
    for name, size in ARMS.items():
        params = spec_args(dict(runtime="plugin", method="dspark", mtp=str(root.resolve()), width_arm=name,
                                num_speculative_tokens=size.draft))
        lookup, graph = dimensions(api, params, 16)
        assert graph == {size.verify+1: 16}
        for n in range(1, 17):
            scheduler = api.scheduler()
            scheduler.requests = {i: NS(is_prefill_chunk=False, num_output_placeholders=0,
                                        num_output_placeholder_steps=0) for i in range(n)}
            scheduler.num_sampled_tokens_per_step = scheduler.decode_stagger = 1
            scheduler.current_step = 0
            for i in range(2):
                step = NS(scheduled_spec_decode_tokens={j: r.spec_token_ids for j, r in scheduler.requests.items()}
                          if i else {}, num_scheduled_tokens=scheduler.requests, num_spec_tokens_to_schedule=lookup[n],
                          pending_structured_output_tokens=False, has_structured_output_spec_decode=False,
                          has_structured_output_requests=False)
                scheduler._update_after_schedule(step)
                assert all(len(r.spec_token_ids) == size.verify and r.num_output_placeholders == 1+i*(size.verify+1)
                           for r in scheduler.requests.values())
        results[name] = dict(capture=graph, draft_rows=size.draft+1, verified=lookup[1:])
    return dict(device_execution=False, arms=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = run(args.upstream)
    save(args.output, result)
    print(result)
