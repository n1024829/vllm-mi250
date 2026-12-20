from dataclasses import dataclass
from types import SimpleNamespace as NS

from tests.helpers.dspark_pair import require
from vllm_cdna2.models.inkling2_mini import draft_evidence


@dataclass(frozen=True)
class Request:
    prompt: int
    cap: int
    # Synthetic target outcomes, one per verification of the preceding proposal.
    accepts: tuple[int, ...]
    eos: bool = False


class Stub:
    """Stand in for the model below the unchanged DraftExecution logger."""

    num_query_per_req = 8

    def __init__(self, mode):
        self.mode = mode

    def _precompute_context_kv(self, start, end, dummy_run=False):
        require(not dummy_run, "Unexpected dummy storage")
        self.context.append([start, end])

    def _generate_draft(self, *args, **kwargs):
        self.callbacks.append("generate")

    def _prepare_graph_replay(self, batch):
        if batch.num_tokens > batch.num_reqs * self.num_query_per_req:
            self._precompute_context_kv(batch.num_reqs * self.num_query_per_req, batch.num_tokens)

    def run_fullgraph(self, desc):
        self.callbacks.append("replay")
        self._prepare_graph_forward(desc.num_reqs, None)

    def _prepare_graph_forward(self, n, metadata):
        self._precompute_context_kv(0, n * 8)

    def propose(self, batch, *args, num_speculative_tokens):
        if num_speculative_tokens == 0 or self.mode == "eager":
            self._precompute_context_kv(0, batch.num_tokens)
            if num_speculative_tokens:
                self._generate_draft()
        else:
            self._prepare_graph_replay(batch)
            self.run_fullgraph(batch)


class Recorder(draft_evidence.DraftExecution):
    def _prepare_graph_replay(self, *args):
        super()._prepare_graph_replay(*args)
        self.callbacks.append("prepare")


class MiniDSparkSpeculator(Recorder, Stub):
    pass


def unused(request, computed, width):
    return computed + width < request.num_tokens or request.num_output_tokens + 1 >= request.max_tokens


def counters(requests):
    """Independent synthetic snapshot from the scripted target outcomes. Unit times are placeholders."""
    accepts = [a for r in requests for a in r.accepts]
    n = len(requests)
    return dict(
        steps=len(accepts),
        proposed=7 * len(accepts),
        verified=7 * len(accepts),
        accepted=sum(accepts),
        prefill_count=n,
        decode_count=n,
        prefill_sum=n,
        decode_sum=n,
        **{f"pos{i}": sum(a > i for a in accepts) for i in range(7)},
    )


def graph_eligible(prefill, slots):
    # A one-token extension over existing context may run as decode in the pinned runner.
    return all(not p or (s["computed"] > 0 and s["width"] == 1) for p, s in zip(prefill, slots, strict=True))


def schedule(group, phase, requests, predicate):
    """Allocate up to 512 target rows, in scripted admission order, then sort slots for the worker."""
    live = {}
    for r in group:
        owner = f"r{len(requests)}"
        requests[owner] = dict(phase=phase, prompt=r.prompt, cap=r.cap)
        live[owner] = NS(plan=r, computed=0, output=0, step=0)
    while live:
        slots = []
        budget = 512
        for owner, state in list(live.items()):
            if not budget:
                break
            r = state.plan
            prefill = state.computed < r.prompt
            width = min(budget, r.prompt - state.computed) if prefill else 8
            require(width <= budget, "Partial verification in synthetic schedule")
            budget -= width
            req = NS(
                num_tokens=r.prompt + state.output,
                num_output_tokens=state.output,
                num_output_placeholders=0,
                max_tokens=r.cap,
            )
            drop = predicate(req, state.computed, width)
            accepted = None if prefill else r.accepts[state.step]
            emitted = int(state.computed + width == r.prompt) if prefill else 1 + accepted
            slot = dict(
                owner=owner,
                computed=state.computed,
                width=width,
                unused=drop,
                accepted=accepted,
                emitted=emitted,
            )
            state.computed += width if prefill else emitted
            state.output += emitted
            state.step += int(not prefill)
            eos = r.eos and state.step == len(r.accepts)
            slot["eos"] = eos
            if eos or state.output == r.cap:
                requests[owner].update(output=state.output, finish="stop" if eos else "length")
                del live[owner]
            slots.append(slot)

        slots.sort(key=lambda s: (s["accepted"] is None, s["width"] != 8, s["width"]))
        yield slots
