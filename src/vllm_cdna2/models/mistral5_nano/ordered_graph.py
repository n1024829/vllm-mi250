"""Shared Nano replay buffers and the isolated short diagnostic.

vLLM still owns the scheduler, page allocation, prefill and sampling. Each
decode copies fresh sparse metadata and recurrent slot indices into stable
storage. Prefill, traces, drafts, and multi-user capture are deliberately
outside this experiment.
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


def window_indices(indices, width):
    """Expand live slot metadata once per compatible group before replay."""
    check(width in (2, 3) and indices.shape == (width + 1,), "Invalid verification window")
    slots, offset = indices[:width], indices[width:]
    return torch.cat((slots, offset + torch.arange(3, device=indices.device), slots.index_select(0, offset)))


def recurrent_one(bank, prefix, x, pool, indices):
    conv, memory = pool
    if len(x) == 1 and len(indices) == 3:
        # K=0 can immediately follow a fully accepted depth-one proposal.
        # Read both the convolution offset and FP32 state before publishing.
        first = indices[:1]
        offset = indices[2:]
        rows = offset + torch.arange(3, device=indices.device)
        history = conv.index_select(0, first)[0].index_select(0, rows)
        state = memory.index_select(0, indices[:2].index_select(0, offset))[0]
        y, past, states = model.gdp_window(bank, prefix + "attention.", x, history, state)
        conv[:, :3].index_copy_(0, first, past[None])
        memory.index_copy_(0, first, states)
        return y
    if len(x) in (2, 3):
        # Keep slot selection on device. The incoming offset can change on
        # every replay, including when a draft was rejected in the last step.
        slots = indices[: len(x)]
        start = slots[:1]
        if len(indices) == len(x) + 4:
            rows, initial_slot = indices[len(x) : -1], indices[-1:]
        else:
            offset = indices[len(x) :]
            rows = offset + torch.arange(3, device=indices.device)
            initial_slot = slots.index_select(0, offset)
        direct = getattr(bank, "direct_mtp", False)
        history = conv[start, rows] if direct else conv.index_select(0, start)[0].index_select(0, rows)
        initial = memory.index_select(0, initial_slot)[0]
        if direct:
            # Read the accepted prefix before overwriting any of its slots.
            # A captured index_copy uses live device indices on every replay.
            def publish(i, state):
                memory.index_copy_(0, slots[i : i + 1], state.unsqueeze(0))

            y, past, _ = bank.ordered.window(
                bank, prefix + "attention.", x, history, initial, publish=publish
            )
        else:
            y, past, states = model.gdp_window(bank, prefix + "attention.", x, history, initial)
        conv.index_copy_(0, start, past[None])
        if not direct:
            memory.index_copy_(0, slots, states)
        return y
    history = conv.index_select(0, indices)[0]
    initial = memory.index_select(0, indices)[0]
    y, past, states = model.gdp_window(bank, prefix + "attention.", x, history, initial)
    conv.index_copy_(0, indices, past[None])
    memory.index_copy_(0, indices, states)
    return y


def live(t):
    return t


def validation_reader(current, rows):
    """Batch small validation reads before replay. Writes still use live device tensors."""
    names = (
        (
            "non_spec_state_indices_tensor",
            "non_spec_query_start_loc",
            "non_spec_token_indx",
            "has_initial_state",
        )
        if rows == 1
        else ("spec_state_indices_tensor", "spec_query_start_loc", "spec_token_indx", "num_accepted_tokens")
    )
    fields = {}
    seen = set()
    for i, kind, _ in layers():
        if kind == "-":
            continue
        _, meta = current[i]
        if meta is None or id(meta) in seen:
            continue
        seen.add(id(meta))
        sparse = ("is_prefilling", "ends", "requests") if rows > 1 else ("is_prefilling", "ends")
        for key in names if kind == "M" else sparse:
            t = getattr(meta, key, None)
            if t is None:
                continue
            if t.numel() > 3 or t.dtype not in (torch.int32, torch.int64, torch.bool):
                return live
            fields[id(t)] = t
    if any(t.is_cuda for t in fields.values()):
        fields = {k: t for k, t in fields.items() if t.is_cuda}
    if not fields or len({t.device for t in fields.values()}) != 1:
        return live
    packed = torch.cat([t.reshape(-1) for t in fields.values()]).cpu()
    parts = packed.split([t.numel() for t in fields.values()])
    values = {key: v.view(t.shape) for (key, t), v in zip(fields.items(), parts, strict=True)}
    return lambda t: values.get(id(t), t)


def slot(meta, count, read=live):
    indices = meta.non_spec_state_indices_tensor
    offsets = meta.non_spec_query_start_loc
    perm = meta.non_spec_token_indx
    initial = meta.has_initial_state
    check(
        meta.spec_state_indices_tensor is None
        and indices.shape == (1,)
        and read(offsets).tolist() == [0, 1]
        and (perm is None or read(perm).tolist() == [0])
        and (initial is None or read(initial).tolist() == [True]),
        "Expected one live decode slot",
    )
    check(0 < read(indices).item() < count, "Out-of-range recurrent slot")
    return indices.long()


def verification_slots(meta, count, rows=2, read=live, *, zero=False):
    width = 1 if zero else rows
    indices = meta.spec_state_indices_tensor
    perm = meta.spec_token_indx
    check(
        meta.non_spec_state_indices_tensor is None
        and indices is not None
        and rows in (2, 3)
        and indices.shape == (1, rows)
        and read(meta.spec_query_start_loc).tolist() == [0, width]
        and (perm is None or read(perm).tolist() == list(range(width)))
        and meta.num_accepted_tokens.shape == (1,),
        "Expected one complete verification request",
    )
    slots = read(indices)[0].tolist()
    accepted = read(meta.num_accepted_tokens).item()
    check(len(set(slots)) == rows and all(0 < slot < count for slot in slots), "Invalid verification slots")
    check(1 <= accepted <= rows, "Invalid incoming acceptance")
    return torch.cat((indices[0], meta.num_accepted_tokens - 1)).long()


def address(t):
    return t.data_ptr(), t.dtype, t.shape, t.stride(), t.device


class Buffers:
    def __init__(self, limit=128, *, rows=1, grouped=False, offsets=False, zero=False):
        self.zero = zero
        self.offsets = offsets
        self.grouped = grouped
        self.rows = rows
        self.limit = limit
        self.cache = {}
        self.pools = {}
        self.inputs = {}
        self.groups = {}

    def update(self, lookup, read=live):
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
                    if self.zero:
                        check(self.rows == 1 and pool[0].shape[1] == 4, "Wrong K=0 cache layout")
                        row = verification_slots(meta, len(pool[0]), 2, read, zero=True)
                    elif self.rows > 1:
                        check(pool[0].shape[1] == self.rows + 2, "Wrong verification convolution width")
                        row = verification_slots(meta, len(pool[0]), self.rows, read)
                        if self.grouped:
                            row = window_indices(row, self.rows)
                    else:
                        row = slot(meta, len(pool[0]), read)
                    if i not in self.inputs:
                        self.inputs[i] = torch.empty_like(row)
                    self.inputs[i].copy_(row)
                else:
                    check(
                        len(meta.slots) == self.rows
                        and len(meta.table) == 1
                        and 0 < meta.maximum <= min(self.limit, pool.p * meta.table.shape[1]),
                        "Expected a short single-user paged batch",
                    )
                    src = meta.table, meta.slots, meta.requests, meta.ends
                    if i not in self.inputs:
                        self.inputs[i] = Batch(
                            *(torch.empty_like(t) for t in src), min(self.limit, pool.p * meta.table.shape[1])
                        )
                        if self.offsets:
                            self.inputs[i].prepare_offsets(pool.p)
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
    def __init__(self, *, warmup=False, rows=1):
        self.rows = rows
        self.warmup = warmup
        self.stream = None
        self.graph = None
        self.calls = 0

    def run(self, fn, x):
        check(
            x.shape == (self.rows, 3072) and x.dtype == torch.bfloat16 and x.is_cuda,
            "Unexpected Nano replay rows",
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
