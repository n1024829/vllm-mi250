"""Replay Mini C4 admission through the locked vLLM FCFS and scheduler source.

Use stand-ins for the request payload and a no-hit, unconstrained KV manager.
Stop at the end of admission, before output construction or any model work.
"""
import argparse
import ast
from collections import deque
from enum import Enum
from itertools import permutations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

from cdna2.compat import check_release
from cdna2.io import digest, read, save, sha
from cdna2.runtime import source_dir


def scheduler(root):
    check_release(root)
    directory = root/"vllm/v1/core/sched"
    cohort = Path(__file__).parents[1]/"mini100_profile/cohort.py"
    scope = dict(Request=object, os=os, Path=Path, read=read, digest=digest, deque=deque, time=time,
                 PauseState=Enum("PauseState", "PAUSED_ALL UNPAUSED"),
                 RequestStatus=Enum("RequestStatus", "WAITING PREEMPTED RUNNING WAITING_FOR_REMOTE_KVS "
                                    "WAITING_FOR_STREAMING_REQ WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR"))
    sources = {}
    for file in (directory/"request_queue.py", directory/"scheduler.py", directory/"async_scheduler.py", cohort):
        sources[file.name] = sha(file)
        tree = ast.parse(file.read_bytes())
        body = []
        for node in tree.body:
            if isinstance(node, (ast.Import,ast.ImportFrom)) and file.name == "request_queue.py":
                if not getattr(node, "module", "").startswith("vllm"):
                    body.append(node)
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name == "Scheduler":
                node.bases = []
                names = {"schedule","get_request_counts","add_request","_enqueue_waiting_request",
                         "_next_waiting_queue","_is_blocked_waiting_status","_holds_kv_blocks",
                         "_reserve_prefill_lookahead","_handle_blocked_waiting_request"}
                node.body = [m for m in node.body if isinstance(m,ast.FunctionDef) and m.name in names]
                fn, = [n for n in node.body if n.name == "schedule"]
                boundary, = [i for i,stmt in enumerate(fn.body) if isinstance(stmt, ast.Assign)
                             and getattr(stmt.targets[0],"id",None) == "new_reqs_data"]
                fn.body[boundary:] = ast.parse("return num_scheduled_tokens").body
            if node.name in {"Scheduler","AsyncScheduler","ProfileScheduler","FCFSRequestQueue",
                             "RequestQueue","SchedulingPolicy"}:
                body.append(node)
        tree.body = ast.parse("from __future__ import annotations").body + body
        exec(compile(tree,str(file),"exec"),scope)
    return scope["ProfileScheduler"], scope, sources


class Request:
    def __init__(self, i, tokens, status):
        self.prompt_token_ids = tokens
        self.request_id = str(i)
        self.max_tokens = self.num_tokens = self.num_prompt_tokens = 64
        self.resumable = self.has_encoder_inputs = False
        self.num_computed_tokens = self.num_preemptions = self.num_stale_output_tokens = 0
        self.prefill_stats = self.lora_request = None
        self.status = status


def empty(cls, scope):
    def noop(*args, **kwargs):
        return None
    queue = scope["FCFSRequestQueue"]
    instance = cls.__new__(cls)
    vars(instance).update(
        requests={}, waiting=queue(), async_kv_waiting=queue(), kv_holding_waiting=queue(),
        deferred_waiting=set(), running=[], connector=None, ec_connector=None, collect_stats=False,
        spec_decode_metrics_level="none", current_step=0, max_num_scheduled_tokens=512,
        vllm_config=NS(profiler_config=NS(profiler=None),speculative_config=NS(max_num_new_slots_for_drafting=0)),
        scheduler_config=NS(max_num_batched_tokens=512, enable_chunked_prefill=True, long_prefill_token_threshold=0,
                            max_async_kv_loads_per_step=None, max_num_inflight_kv_loads=None),
        _pause_state=scope["PauseState"].UNPAUSED, pp_microbatch_cap=None, max_num_encoder_input_tokens=0,
        can_skip_drafts=False, kv_cache_manager=NS(new_step_starts=noop, allocate_slots=lambda *a,**k:object(),
                     record_prefix_cache_stats=noop, get_blocks=noop),
        lora_config=None, cache_aware_window=0, num_waiting_for_streaming_input=0,
        max_num_running_reqs=4, max_num_active_reqs=4, aux_output_connector=None, prefix_replay_tokens=0,
        _get_local_prefix_cache_hit=lambda *_:((),0,0,False), _ec_transfer_pending=lambda *_:False,
        _set_kv_fetch_stage=noop, _mark_prefix_replay=lambda *_:0, num_spec_tokens=7, dynamic_sd_lookup=None,
        num_sampled_tokens_per_step=1, need_mamba_block_aligned_split=False, num_prefill_lookahead=1,
        num_lookahead_tokens=7, is_encoder_decoder=False, scheduler_reserve_full_isl=True,
        _unreserve_parked=noop, _parked_reservations={}, _inflight_prefills=set())
    return instance


def rehearse(root):
    cls, scope, sources = scheduler(root)
    tokens = [[i+1]*64 for i in range(4)]
    with TemporaryDirectory() as tmp, patch.dict(os.environ, CDNA2_EVIDENCE_DIR=tmp):
        save(Path(tmp)/"profile-cohort.json", dict(prompts=list(map(digest,tokens)), marker="offline"))
        save(Path(tmp)/"draft-phase.json", "offline")
        for order in permutations(range(4)):
            s = empty(cls, scope)
            for j,i in enumerate(order):
                s.add_request(Request(i,tokens[i],scope["RequestStatus"].WAITING))
                if j < 3 and (s.requests or s.get_request_counts() != (0,0)):
                    raise ValueError("Premature admission")
            if s.get_request_counts() != (0,4):
                raise ValueError("Expected full cohort")
            output = s.schedule()
            if (list(output.items()) != [(str(i),64) for i in range(4)] or s.get_request_counts() != (4,0)
                    or [r.request_id for r in s.running] != list("0123")):
                raise ValueError("Unexpected first prefill")
    return dict(device_execution=False, permutations=24, prefill=256, requests=4, sources=sources,
                synthetic_prompts=True, stub_kv=True, boundary="new_reqs_data")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--root", type=Path, default=source_dir())
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use fresh output")
    save(args.out,rehearse(args.root))
