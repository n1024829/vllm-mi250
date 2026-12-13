"""CPU witness for scheduled zero-proposal calls. No model or device initialization."""

import argparse
import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from cdna2 import draft_evidence
from cdna2.compat import check_release
from cdna2.io import rows, save, sha
from scripts import dspark_pair


def method(path, cls, name, **env):
    tree = ast.parse(path.read_bytes())
    owner, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls]
    fn, = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name]
    fn.decorator_list = []
    mod = ast.parse("from __future__ import annotations")
    mod.body.append(fn)
    exec(compile(mod, str(path), "exec"), env)
    return env[name]


def witness(source, out):
    check_release(source)
    root = source / "vllm/v1"
    scheduler = root / "core/sched/scheduler.py"
    spec = root / "worker/gpu/spec_decode/dflash/speculator.py"
    runner = root / "worker/gpu/model_runner.py"
    unused = method(scheduler, "Scheduler", "_drafts_unused")
    seen = []

    class Stub:
        propose = method(spec, "DFlashSpeculator", "propose",
                         prepare_dflash_inputs=lambda *a: seen.append("input preparation"))
        context_kv_only = False
        pcp_manager = None
        num_query_per_req = 8
        max_model_len, max_num_reqs, max_num_tokens = 4096, 16, 512
        draft_kv_cache_group_ids = [0]
        draft_kv_cache_group_id = 0
        block_tables = NS(block_sizes=[16], slot_mappings=[None], input_block_tables=[None],
                          cp_rank=0, cp_interleave=1)
        attn_groups = [[NS(kernel_block_stride=None)]]
        _context_slot_mappings = [None]
        input_buffers = context_positions = sample_indices = sample_pos = sample_idx_mapping = None
        temperature = seeds = None
        parallel_drafting_token_id = 0
        num_speculative_steps = 7
        dcp_size = 1
        sample_from_anchor = False
        draft_tokens = np.zeros((1, 7))

        def _store_hidden_states(self, n, *args):
            seen.append(["features", n])

        def _precompute_context_kv(self, start, end, dummy):
            seen.append(["context", start, end, dummy])

    class MiniDSparkSpeculator(draft_evidence.DraftExecution, Stub):
        pass

    out.mkdir(parents=True)
    worker = MiniDSparkSpeculator()
    cases = []
    with patch.dict(os.environ, CDNA2_EVIDENCE_DIR=str(out)):
        for phase, width, computed, known, output in (
            ("chunk", 512, 0, 1024, 0), ("last", 8, 1150, 1151, 127)
        ):
            request = NS(num_tokens=known, num_output_tokens=output, max_tokens=128, num_output_placeholders=0)
            if not unused(None, request, computed, width):
                raise ValueError("Unexpected scheduler decision")
            prefill = phase == "chunk"
            batch = NS(num_tokens=width, num_tokens_after_padding=width, num_reqs=1,
                       seq_lens_cpu_upper_bound=np.array([computed+width]), num_draft_tokens=0 if prefill else 7,
                       num_scheduled_tokens=[width], is_prefilling_np=[prefill], has_prefill=prefill,
                       decode_graph_eligible=not prefill)
            draft_evidence.mark(out, "synthetic", phase)
            seen.clear()
            worker.propose(batch, *([None]*10), num_speculative_tokens=0)
            call = rows(out / "draft-calls.jsonl")[-1]
            if seen != ["input preparation", ["features", width], ["context", 0, width, False]]:
                raise ValueError("Expected only context storage")
            try:
                draft_evidence.classify(call, "eager", 8)
            except ValueError as exc:
                cases.append(dict(phase=phase, skipped=True, events=list(seen),
                                  execution=call["execution"], original_rejection=str(exc)))
            else:
                raise ValueError("Review changed comparison semantics")
            dspark_pair.mark(out, "synthetic", phase)
            worker.propose(batch, *([None]*10), num_speculative_tokens=0)
            observed = rows(out / "draft-calls.jsonl")[-1]
            kind = dspark_pair.kind_of(observed, "eager")
            if kind != ("context" if prefill else "terminal"):
                raise ValueError("Unrecognized context-only call")
            cases[-1].update(diagnostic_kind=kind, requested=observed["requested_steps"])
    save(out / "summary.json", dict(simulated=True, cases=cases,
                                    files={p.name: sha(p) for p in (scheduler, spec, runner)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    witness(args.source, args.output)
