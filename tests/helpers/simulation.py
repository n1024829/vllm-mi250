import os
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.helpers import cpu_dspark as cpu
from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2_mini import draft_evidence
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs


def simulate(out, asynchronous=False, backend=None, late_return=False):
    """Stock recorder, smoke observer, scripted scheduler and model returns."""
    factory, predicate, array = backend or (cpu.MiniDSparkSpeculator, cpu.unused, list)
    worker = factory("eager")
    worker.context, worker.callbacks = [], []
    start = "private-start"
    out.mkdir(parents=True)
    obs.arm(out, start)
    obs.observe_worker(worker, out)
    save(out / "dispatch.json", dict(start_id=start))

    class Scheduler:
        requests = {}

        def _min_in_flight_output_tokens(self, req):
            return max(1, req.num_output_placeholder_steps)

        def _drafts_unused(self, req, computed, width):
            return predicate(req, computed, width) or (
                req.num_output_tokens + req.num_output_placeholder_steps + 1 >= req.max_tokens
            )

        def _update_after_schedule(self, step):
            for name, width in step.num_scheduled_tokens.items():
                r = self.requests[name]
                r.num_computed_tokens += width
                if asynchronous and r.num_computed_tokens >= r.num_tokens + r.num_output_placeholders:
                    r.num_output_placeholder_steps += 1
                    r.num_output_placeholders += len(step.scheduled_spec_decode_tokens.get(name, ())) + 1

        def update_from_output(self, step, output):
            for name, ids in zip(output.req_ids, output.sampled_token_ids, strict=True):
                if not ids or self.requests[name].is_finished():
                    continue
                r = self.requests[name]
                capacity = 1 + len(step.scheduled_spec_decode_tokens.get(name, ()))
                if asynchronous:
                    r.num_output_placeholder_steps -= 1
                    r.num_output_placeholders -= capacity
                del ids[r.max_tokens - r.num_output_tokens :]
                r.num_computed_tokens -= capacity - len(ids)
                r.num_output_tokens += len(ids)
                r.num_tokens += len(ids)
            return "unchanged"

    scheduler = Scheduler()
    obs._instrument_scheduler(Scheduler, out, start)
    specs = {}
    pending = []

    def admit(name):
        r = NS(
            num_tokens=specs[name]["prompt"],
            num_prompt_tokens=specs[name]["prompt"],
            max_tokens=specs[name]["cap"],
            num_output_tokens=0,
            num_computed_tokens=0,
            num_output_placeholders=0,
            num_output_placeholder_steps=0,
        )
        r.is_finished = lambda: r.num_output_tokens == r.max_tokens
        r.get_finished_reason = lambda: "length" if r.is_finished() else None
        scheduler.requests[name] = r

    def finish():
        assert scheduler.update_from_output(*pending.pop(0)) == "unchanged"

    def visit(group, phase):
        draft_evidence.mark(out, start, phase)
        for slots in cpu.schedule(group, phase, specs, cpu.unused):
            names = [s["owner"] for s in slots]
            new = [n for n in names if n not in scheduler.requests]
            for name in new:
                admit(name)
            sizes = [s["width"] for s in slots]
            reqs = [scheduler.requests[n] for n in names]
            prefill = [s["accepted"] is None for s in slots]
            incoming = [0 if flag else 7 for flag in prefill]
            computed = [r.num_computed_tokens for r in reqs]
            skip = all(
                scheduler._drafts_unused(r, r.num_computed_tokens, s["width"])
                for r, s in zip(reqs, slots, strict=True)
            )
            step = NS(
                num_scheduled_tokens=dict(zip(names, sizes, strict=True)),
                preempted_req_ids=set(),
                scheduled_spec_decode_tokens={n: [0] * 7 for n, k in zip(names, incoming, strict=True) if k},
                scheduled_new_reqs=[NS(req_id=n) for n in new],
                skip_drafts=skip,
                num_spec_tokens_to_schedule=7,
            )
            batch = NS(
                req_ids=names,
                num_reqs=len(names),
                idx_mapping_np=[int(n[1:]) for n in names],
                num_scheduled_tokens=sizes,
                num_tokens=sum(sizes),
                num_tokens_after_padding=sum(sizes),
                num_computed_tokens_np=computed,
                prefill_len_np=[r.num_prompt_tokens for r in reqs],
                num_draft_tokens=sum(incoming),
                num_draft_tokens_per_req=incoming if any(incoming) else None,
                is_prefilling_np=prefill,
                has_prefill=any(prefill),
                query_start_loc=None,
                decode_graph_eligible=cpu.graph_eligible(prefill, slots),
                seq_lens_cpu_upper_bound=array([n + size for n, size in zip(computed, sizes, strict=True)]),
            )
            if phase != "startup":
                scheduler._update_after_schedule(step)
            worker.propose(batch, *([None] * 10), num_speculative_tokens=0 if skip else 7)
            if phase == "startup":
                break  # Worker-generated boot warmup, no scheduler callback.
            output = NS(
                req_ids=names,
                sampled_token_ids=[[42] * s["emitted"] for s in slots],
                num_drafted_tokens_per_req=incoming,
                num_verified_tokens_per_req=incoming,
            )
            if late_return and phase == "measured-0" and skip and any(incoming):
                # The outstanding verification accepts all seven. Only two fit,
                # so even the already-issued final verification returns too late.
                pending[0][1].sampled_token_ids = [[42] * 8]
            pending.append((step, output))
            if len(pending) > int(asynchronous):
                finish()
        while pending:
            finish()

    with patch.dict(os.environ, VLLM_CDNA2_EVIDENCE_DIR=str(out)):
        a, b = (cpu.Request(length, 16, (7, 6)) for length in (65, 1025))
        visit([a], "startup")
        for group in ([a], [b], [a, b], [b, a], [a], [cpu.Request(72, 9, (7,))]):
            visit(group, "recovery")
        measured = cpu.Request(1024, 128, (0,) + (7,) * 15 + (3, 0, 0))
        visit([measured], "measured-0")
        if late_return:
            measured = cpu.Request(1024, 128, measured.accepts[:-2] + (7,))
        save(out / "counters.json", cpu.counters([measured]))
    return start
