"""Shared Nano replay buffers and the isolated short diagnostic.

vLLM still owns the scheduler, page allocation, prefill and sampling. Each
decode copies fresh sparse metadata and recurrent slot indices into stable
storage. The isolated diagnostic remains single-request.
"""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5_nano import model
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.sparse import Batch


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def recurrent_rows(bank, prefix, x, pool, indices):
    """Each request advances once. Adjacent rows never form a GDP window."""
    conv, memory = pool
    histories = conv.index_select(0, indices)
    initial = memory.index_select(0, indices)
    outputs, past, states = zip(
        *(
            model.gdp_window(bank, prefix + "attention.", row, histories[i], initial[i])
            for i, row in enumerate(x.split(1))
        )
    )
    conv.index_copy_(0, indices, past[0][None] if len(x) == 1 else torch.stack(past))
    memory.index_copy_(0, indices, states[0] if len(x) == 1 else torch.cat(states))
    return outputs[0] if len(x) == 1 else torch.cat(outputs)


def slot(meta, count, rows=1):
    indices = meta.non_spec_state_indices_tensor
    offsets = meta.non_spec_query_start_loc
    perm = meta.non_spec_token_indx
    initial = meta.has_initial_state
    check(
        meta.spec_state_indices_tensor is None
        and indices.shape == (rows,)
        and indices.dtype in (torch.int32, torch.int64)
        and offsets is not None
        and offsets.tolist() == list(range(rows + 1))
        and (perm is None or perm.tolist() == list(range(rows)))
        and (initial is None or initial.tolist() == [True] * rows),
        "Expected one live decode token per slot",
    )
    live = indices.tolist()
    check(min(live) > 0 and max(live) < count, "Invalid recurrent slots")
    if len(set(live)) != rows:
        # A normal forward would also overwrite another request's state.
        raise RuntimeError("Duplicate Nano recurrent slot")
    return indices.long()


def address(t):
    return t.data_ptr(), t.dtype, t.shape, t.stride(), t.device


class Buffers:
    def __init__(self, limit=128, rows=1):
        self.limit = limit
        self.rows = rows
        self.cache = {}
        self.pools = {}
        self.inputs = {}
        self.groups = {}

    def update(self, lookup):
        groups = {}
        prepared = {}
        for i, kind, _ in layers():
            if kind == "-":
                continue
            pool, meta = lookup(i)
            signature = (kind, id(meta))
            group = groups.setdefault(signature, i)
            check(self.groups.setdefault(i, group) == group, "Metadata grouping changed")
            key = (
                tuple(address(t) for t in pool)
                if kind == "M"
                else (address(pool.cache), getattr(pool, "index_mode", None))
            )
            check(self.cache.setdefault(i, key) == key, "Cache reallocated")
            # A pointer comparison alone cannot detect allocator address reuse.
            self.pools.setdefault(i, pool)
            if group == i:
                if kind == "M":
                    check(len(pool[0]) == len(pool[1]), "Invalid recurrent pool")
                    row = slot(meta, len(pool[0]), self.rows)
                    if i not in self.inputs:
                        self.inputs[i] = torch.empty_like(row)
                    self.inputs[i].copy_(row)
                else:
                    check(
                        len(meta.slots) == self.rows
                        and len(meta.table) == self.rows
                        and 0 < meta.maximum <= min(self.limit, pool.p * meta.table.shape[1]),
                        "Expected one paged token per decode row",
                    )
                    src = meta.table, meta.slots, meta.requests, meta.ends
                    if i not in self.inputs:
                        self.inputs[i] = Batch(
                            *(torch.empty_like(t) for t in src), min(self.limit, pool.p * meta.table.shape[1])
                        )
                    dst = self.inputs[i]
                    for d, s in zip((dst.table, dst.slots, dst.requests, dst.ends), src):
                        check(
                            d.shape == s.shape and d.dtype == s.dtype and d.device == s.device,
                            "Sparse input changed shape",
                        )
                        d.copy_(s)
            elif kind == "M":
                check(
                    len(pool[0]) == len(pool[1]) == len(prepared[group][0][0]),
                    "Unequal recurrent slot capacity",
                )
            else:
                check(pool.p == prepared[group][0].p, "Unequal sparse block sizes")
            prepared[i] = self.pools[i], self.inputs[group]
        check(len(prepared) == 40, "Expected all cache layers")
        return prepared


class Replay:
    def __init__(self, *, warmup=False):
        self.warmup = warmup
        self.stream = None
        self.graph = None
        self.calls = 0

    def run(self, fn, x):
        check(
            1 <= len(x) <= 4 and x.shape == (len(x), 3072) and x.dtype == torch.bfloat16 and x.is_cuda,
            "Expected one to four Nano rows",
        )
        if self.stream is None:
            self.buffer = x.clone()
            self.stream = torch.cuda.Stream()
            if self.warmup:
                # hipBLASLt handles are stream-local. Use this real step once,
                # then capture on the same stream at the next eligible step.
                caller = torch.cuda.current_stream()
                self.stream.wait_stream(caller)
                with torch.cuda.stream(self.stream):
                    result = fn(self.buffer)
                caller.wait_stream(self.stream)
                result.record_stream(caller)
                return result
        else:
            check(x.shape == self.buffer.shape, "Replay batch size changed")
            self.buffer.copy_(x)
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.output = fn(self.buffer)
        self.graph.replay()
        self.calls += 1
        return self.output.clone()


@contextmanager
def replay(target):
    check(
        target.tp == 1
        and not target.draft
        and target.model.serial_projections
        and target.model.observer is None,
        "Expected serial target-only engine",
    )
    inputs = Buffers()
    body, head = Replay(), Replay()
    original = model.target
    logits = target.compute_logits
    prefills = 0

    def run(bank, embeddings, lookup, reduce):
        nonlocal prefills
        check(bank is target.model and bank.observer is None, "Unexpected bank or observer")
        if len(embeddings) != 1:
            prefills += 1
            return original(bank, embeddings, lookup, reduce)
        check(prefills > 0, "A real prefill must precede graph replay")
        meta = inputs.update(lookup)

        def forward(buf):
            return original(bank, buf, meta.__getitem__, reduce)

        return body.run(forward, embeddings)

    with (
        patch.object(model, "target", run),
        patch.object(target, "compute_logits", lambda x: head.run(logits, x)),
    ):
        yield body, head
