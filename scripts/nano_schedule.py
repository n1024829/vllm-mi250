"""Generate synthetic continuous-batch traces for Nano CPU isolation checks.

Steps count scheduler iterations, never milliseconds. No model, device or server.
"""

import argparse
import json
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Request:
    prompt: int
    output: int
    arrival: int = 0
    cancel: int | None = None

    def __post_init__(self):
        if not (
            all(type(i) is int for i in (self.prompt, self.output, self.arrival))
            and self.arrival >= 0
            and min(self.prompt, self.output) >= 1
            and self.prompt + self.output <= 4096
            and (self.cancel is None or type(self.cancel) is int and self.cancel >= self.arrival)
        ):
            raise ValueError("Invalid 4K request")


@dataclass(frozen=True)
class Row:
    request: int
    slot: int
    start: int
    end: int
    prefill: bool
    pages: tuple[int, ...]

    def writes(self, block):
        for position in range(self.start, self.end):
            yield self.pages[position // block] * block + position % block


@dataclass(frozen=True)
class Step:
    tick: int
    rows: tuple[Row, ...]
    cancelled: tuple[int, ...]
    completed: tuple[int, ...]


def _chunk(left, budget, peers, adaptive):
    width = min(left, budget)
    if adaptive:
        width = min(width, budget // peers)
        # The ordered GDP prefill fast path requires >16 rows. Avoid
        # stranding a small tail when both calls can use that path.
        if 0 < left - width <= 16 and left >= 34:
            width = left - 17
    return width


def schedule(requests, *, slots=4, budget=512, block=1408, adaptive=False, seed=0):
    """FIFO admission, decode priority, fresh metadata on every step.

    Reserve enough sparse blocks for all slots, with page zero and recurrent
    index zero excluded. Deliberately permute rows independently of slots.
    """
    if not (
        all(type(i) is int for i in (slots, budget, block))
        and 1 <= slots <= 32
        and slots <= budget <= 512
        and 16 <= block <= 4096
        and block % 16 == 0
    ):
        raise ValueError("Invalid simulation geometry")
    rng = Random(seed)
    pending = deque(sorted(range(len(requests)), key=lambda i: requests[i].arrival))
    waiting = OrderedDict()
    deadlines = defaultdict(list)
    available = list(range(1, slots + 1))
    pages = list(range(1, slots * ((4096 + block - 1) // block) + 1))
    rng.shuffle(pages)
    live = {}
    tick = 0

    def release(i):
        slot, _, table = live.pop(i)
        available.append(slot)
        pages.extend(table)

    while pending or waiting or live:
        if not live and not waiting:
            tick = requests[pending[0]].arrival
        while pending and requests[pending[0]].arrival == tick:
            i = pending.popleft()
            waiting[i] = None
            if requests[i].cancel is not None:
                deadlines[requests[i].cancel].append(i)

        cancelled = []
        for i in list(live):
            if requests[i].cancel == tick:
                release(i)
                cancelled.append(i)
        # Only visit queued requests whose cancellation is due. A request
        # admitted or finished since arrival no longer owns a queue entry.
        for key in deadlines.pop(tick, ()):
            if key in waiting:
                del waiting[key]
                cancelled.append(key)
        while available and waiting:
            first, _ = waiting.popitem(last=False)
            live[first] = available.pop(), 0, []

        decode = [i for i, (_, pos, _) in live.items() if pos >= requests[i].prompt]
        prefill = [i for i in live if i not in decode]
        rows = []
        completed = []
        remaining = budget
        for i in decode + prefill:
            if not remaining:
                break
            slot, start, table = live[i]
            req = requests[i]
            is_prompt = start < req.prompt
            peers = len(live) - len(rows)
            width = _chunk(req.prompt - start, remaining, peers, adaptive) if is_prompt else 1
            end = start + width
            remaining -= width
            while len(table) * block < end:
                table.append(pages.pop())
            rows.append(Row(i, slot, start, end, is_prompt, tuple(table)))
            live[i] = slot, end, table
            # The final prefill row samples output token one.
            if end == req.prompt + req.output - 1:
                completed.append(i)
        rng.shuffle(rows)
        yield Step(tick, tuple(rows), tuple(cancelled), tuple(completed))
        for i in completed:
            release(i)
        tick += 1


def summarize(requests, **options):
    counts = Counter()
    for step in schedule(requests, **options):
        counts["completed"] += len(step.completed)
        counts["cancelled"] += len(step.cancelled)
        if not step.rows:
            continue
        counts["batches"] += 1
        prompts = [r for r in step.rows if r.prefill]
        counts["mixed"] += 0 < len(prompts) < len(step.rows)
        counts["short_prefills"] += sum(r.end - r.start <= 16 for r in prompts)
        counts["prefills"] += len(prompts)
        counts["tokens"] += sum(r.end - r.start for r in step.rows)
        if not prompts:
            counts[f"decode_{len(step.rows)}"] += 1
        for row in prompts:
            request = requests[row.request]
            if row.end == request.prompt:
                counts["last_first_token_steps"] = max(
                    counts["last_first_token_steps"], step.tick - request.arrival + 1
                )
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args()
    # Pair one boundary prompt with three shorter histories, then reverse.
    for prompt in (125, 513, 2045, 4088):
        work = [Request(prompt, 8), Request(64, 64), Request(128, 64), Request(257, 64)]
        for order in ("forward", "reverse"):
            for adaptive in (False, True):
                counts = summarize(work, slots=args.slots, adaptive=adaptive)
                print(json.dumps(dict(prompt=prompt, order=order, adaptive=adaptive, counts=counts)))
            work.reverse()
