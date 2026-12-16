"""Scripted scheduler and draft callbacks for offline native receipt tests."""

import os
from types import SimpleNamespace as NS
from unittest.mock import patch

from cdna2 import dspark_observe as observe
from cdna2.io import read
from cdna2.mini_width import width as mini_width
from scripts import cpu_dspark


class MiniDSparkSpeculator(cpu_dspark.MiniDSparkSpeculator):
    """Use the real worker recorder, simulating the return of a FULL graph."""

    def run_fullgraph(self, batch):
        self.query_cudagraph_manager.run_fullgraph(
            NS(cg_mode=NS(name="FULL"), num_reqs=batch.num_reqs, num_tokens=batch.num_reqs * self.num_query_per_req))


class Simulation:
    def __init__(self, directory, mode, width_arm=None):
        self.directory = directory
        self.mode = mode
        self.worker = MiniDSparkSpeculator(mode)
        self.sizes = mini_width(width_arm)
        self.worker.num_query_per_req = self.sizes.draft + 1
        self.worker._observed_target_width = self.sizes.verify + 1
        self.worker.context, self.worker.callbacks = [], []
        self.worker.query_cudagraph_manager = NS(run_fullgraph=lambda desc: None)
        observe.observe_worker(self.worker, directory)

        # The observer wraps a class. Give every engine its own isolated class.
        class Scheduler:
            requests = {}
            _drafts_unused = staticmethod(cpu_dspark.unused)

            def _update_after_schedule(self, step):
                for name, width in step.num_scheduled_tokens.items():
                    self.requests[name].num_computed_tokens += width

            def update_from_output(self, step, out):
                for name, ids in zip(out.req_ids, out.sampled_token_ids, strict=True):
                    r = self.requests[name]
                    if ids:
                        capacity = 1 + len(step.scheduled_spec_decode_tokens.get(name, ()))
                        r.num_computed_tokens -= capacity - len(ids)
                        r.output_token_ids.extend(ids)
                        r.num_output_tokens += len(ids)
                        r.num_tokens += len(ids)

        observe._instrument_scheduler(Scheduler, directory, read(directory / observe.MARKER)["start_id"])
        self.scheduler = Scheduler()
        self.serial = 0

    def visit(self, requests, *, stride=2, fallback=False):
        """One cohort, with fresh owners even on repeated prompts and slot reuse."""
        active = {}
        for slot, (prompt, ids, cap, finish) in enumerate(requests):
            name = str(self.serial)
            self.serial += 1
            req = NS(slot=slot, prompt_token_ids=prompt, num_prompt_tokens=len(prompt),
                     num_computed_tokens=0, num_tokens=len(prompt), max_tokens=cap,
                     num_output_placeholders=0, num_output_placeholder_steps=0,
                     output_token_ids=[], num_output_tokens=0, target=ids)
            req.is_finished = lambda r=req: r.num_output_tokens == len(r.target)
            req.get_finished_reason = lambda r=req, reason=finish: reason if r.is_finished() else None
            active[name] = self.scheduler.requests[name] = req
        self.worker.mode = "eager" if fallback else self.mode
        with patch.dict(os.environ, CDNA2_EVIDENCE_DIR=str(self.directory)):
            while active:
                self._step(active, stride)
                active = {k: r for k, r in active.items() if not r.is_finished()}

    def _step(self, active, stride):
        # Admit in request order. Reserve space for all live decode slots and
        # share remaining prefill space among the prompts (including recovery B).
        widths, incoming, new = {}, {}, []
        remaining = {k: r.num_prompt_tokens - r.num_computed_tokens for k, r in active.items()}
        prefill_count = sum(v > 0 for v in remaining.values())
        budget = 512 - (self.sizes.verify + 1) * (len(active) - prefill_count)
        for k in sorted(active, key=remaining.get):
            if remaining[k] > 0:
                widths[k] = min(remaining[k], budget // prefill_count)
                prefill_count -= 1
                budget -= widths[k]
            else:
                widths[k] = self.sizes.verify + 1
                incoming[k] = [0] * self.sizes.verify
            if not active[k].num_computed_tokens:
                new.append(NS(req_id=k))
        scheduled = {k: widths[k] for k in active}
        skip = all(cpu_dspark.unused(r, r.num_computed_tokens, widths[k]) for k, r in active.items())
        step = NS(num_scheduled_tokens=scheduled, scheduled_new_reqs=new, preempted_req_ids=set(),
                  scheduled_spec_decode_tokens=incoming, skip_drafts=skip, num_spec_tokens_to_schedule=self.sizes.verify)
        names = sorted(active, key=lambda k: (k not in incoming, widths[k] != self.sizes.draft+1, widths[k]))
        reqs = [active[k] for k in names]
        sizes = [widths[k] for k in names]
        counts = [len(incoming.get(k, ())) for k in names]
        prefill = [k not in incoming for k in names]
        eligible = all(not flag or (size == 1 and r.num_computed_tokens > 0)
                       for flag, size, r in zip(prefill, sizes, reqs, strict=True))
        batch = NS(req_ids=names, num_reqs=len(names), num_tokens=sum(sizes), num_tokens_after_padding=sum(sizes),
                   idx_mapping_np=[r.slot for r in reqs], num_computed_tokens_np=[r.num_computed_tokens for r in reqs],
                   prefill_len_np=[r.num_prompt_tokens for r in reqs], num_scheduled_tokens=sizes,
                   num_draft_tokens=sum(counts), num_draft_tokens_per_req=counts if incoming else None,
                   is_prefilling_np=prefill, has_prefill=any(prefill), decode_graph_eligible=eligible)
        self.scheduler._update_after_schedule(step)
        self.worker.propose(batch, num_speculative_tokens=0 if skip else self.sizes.verify)
        sampled = []
        for k, r in zip(names, reqs, strict=True):
            n = stride if k in incoming else int(widths[k] == remaining[k])
            sampled.append(r.target[r.num_output_tokens:r.num_output_tokens+n])
        counts = counts if incoming else None
        self.scheduler.update_from_output(step, NS(req_ids=names, sampled_token_ids=sampled,
            num_drafted_tokens_per_req=counts, num_verified_tokens_per_req=counts))
