# SPDX-License-Identifier: Apache-2.0
"""Instance-local replay for ordered target decode on an eager host."""

from types import MappingProxyType

import torch

from vllm_cdna2.models.mistral5_nano import model
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.ordered_graph import Buffers, Replay, address
from vllm_cdna2.models.mistral5_nano.sparse import TOP

KERNEL_COUNTS = ("conv_count", "rms_count", "wave64_count", "softmax_count")


def capacity(lookup, rows=1, *, fused=False):
    """Reject profiling, padding and even a one-row prefill before any writes."""
    maximum = None
    seen = set()
    for i, kind, _ in layers():
        if kind == "-":
            continue
        pool, meta = lookup(i)
        if meta is None:
            return None
        if id(meta) in seen:
            continue
        seen.add(id(meta))
        if kind == "M":
            if meta.num_prefills or meta.num_decodes != rows or meta.non_spec_state_indices_tensor is None:
                return None
        else:
            prefilling = meta.is_prefilling
            if (
                prefilling is None
                or prefilling.shape != (rows,)
                or any(prefilling.tolist())
                or meta.table.ndim != 2
                or len(meta.table) != rows
                or any(t.shape != (rows,) for t in (meta.ends, meta.requests, meta.slots))
                or not 1 < meta.maximum <= min(4096, pool.p * meta.table.size(1))
                or (maximum is not None and maximum != meta.maximum)
            ):
                return None
            if not all(1 < end <= meta.maximum for end in meta.ends.tolist()):
                return None
            if rows > 1 or fused:
                # Batch.from_common emits one token per scheduler row in order.
                slots = meta.slots.tolist()
                if min(slots) < 0 or meta.requests.tolist() != list(range(rows)):
                    return None
                if len(set(slots)) != rows:
                    raise RuntimeError("Duplicate Nano sparse write slot")
            maximum = meta.maximum
    # Keep short requests cheap, and avoid the indexer until sparse selection
    # is needed. Ordered attention uses live lengths for paired reductions.
    return next(width for width in (128, TOP, 4096) if maximum <= width)


def decode_rows(x, maximum):
    return (
        x.ndim == 2
        and 1 <= len(x) <= maximum
        and x.size(1) == 3072
        and x.dtype == torch.bfloat16
        and x.is_cuda
    )


class DecodeGraph:
    """One serialized vLLM target, one resident body and one vocabulary graph."""

    def __init__(self, *, c4=False, writers=None):
        self.max_rows = 4 if c4 else 1
        self.body_replays = dict.fromkeys(range(1, self.max_rows + 1), 0)
        self.head_replays = self.body_replays.copy()
        # Freeze once per engine. Reconfigure only on a fresh engine.
        self.writers = MappingProxyType(dict(writers or {}))
        self.writer_counts = {rows: dict(warmup=0, capture=0, replay=0) for rows in self.writers}
        self.replay_count = 0
        self.body_captures = self.head_captures = self.evictions = 0
        self.failed = False
        self.pending_head = False
        self.inputs = self.body = self.head = None
        self.owner = self.identity = None

    def invalidate(self):
        if self.owner is not None:
            # Don't release captured addresses until the last submission drains.
            self.owner.synchronize()
            self.evictions += 1
        self.inputs = self.body = self.head = None
        self.owner = self.identity = None
        self.pending_head = False

    def __call__(self, target, x):
        if self.failed:
            raise RuntimeError("Nano graph failed, restart the engine")
        self.pending_head = False
        bank = target.model

        def eager():
            return model.target(bank, x, target.lookup, target.reduce)

        eligible = decode_rows(x, self.max_rows) and bank.observer is None
        if not eligible and self.owner is None:
            return eager()
        stream = torch.cuda.current_stream(x.device)
        if self.owner is not None and self.owner != stream:
            self.invalidate()
        if not eligible:
            return eager()
        if not (
            target.candidate
            and target.tp == 1
            and not target.draft
            and bank.ordered
            and bank.serial_projections
        ):
            raise ValueError("Expected ordered TP1 target")
        current = {i: target.lookup(i) for i, kind, _ in layers() if kind != "-"}
        rows = len(x)
        choice = self.writers.get(rows)
        limit = capacity(current.__getitem__, rows, fused=choice is not None)
        if limit is None:
            return eager()
        # Bank.load forbids weight reload. Pin the ordered tables and head too.
        identity = (bank, bank.ordered, address(target.lm_head.weight))
        if self.owner is not None and (self.identity != identity or self.inputs.rows != rows):
            self.invalidate()
        if self.owner is None:
            self.owner = stream
            self.identity = identity
            self.head = Replay(warmup=True)
        if self.inputs is None or self.inputs.limit != limit:
            # The vocabulary operation is independent of the attention width.
            if self.inputs is not None:
                self.owner.synchronize()
                self.evictions += 1
            self.inputs = Buffers(limit, rows)
            self.body = Replay(warmup=True)
            self.captured = {}
        try:
            prepared = self.inputs.update(current.__getitem__)
        except ValueError:
            # Grouping, layout or backing storage changed, or no live slot.
            # No cache writes have been submitted yet.
            self.invalidate()
            return eager()

        # Choose on the host outside capture. Only shape-static arithmetic
        # runs on the replay stream after validation of live metadata.
        writes = 0
        if choice is not None:
            from vllm_cdna2.models.mistral5_nano.ordered_writer import launch

            def write(streams, update, gains):
                nonlocal writes
                out = launch(streams, update, gains, writer=choice)
                writes += 1
                return out

        def forward(buf):
            if choice is None:
                return model.target(bank, buf, prepared.__getitem__, target.reduce)
            return model.target(bank, buf, prepared.__getitem__, target.reduce, writer=write)

        # Once warmup or replay begins, a failure can leave partial KV/GDP
        # writes. Never retry the same input eagerly, even on a clone failure.
        self.failed = True
        dispatch = getattr(bank.ordered, "finalist", None)
        selected = dispatch is not None and dispatch.plan.rows == rows
        if selected:
            forward = dispatch.bind(forward)
        before = self.body.calls
        if not before:
            kernel_counts = {name: getattr(bank.ordered, name, 0) for name in KERNEL_COUNTS}
        output = self.body.run(forward, x)
        if choice is not None:
            counts = self.writer_counts[rows]
            if before == 0:
                # First call warms, second captures and submits the graph.
                # Later replays bypass Python. Count submitted writer nodes
                # separately from Python launches, never as measured time.
                if writes != 72:
                    raise RuntimeError("Incomplete Nano graph writer dispatch")
                counts["capture" if self.body.calls else "warmup"] += writes
            counts["replay"] += 72 * (self.body.calls - before)
        self.body_captures += int(before == 0 and self.body.calls > 0)
        self.replay_count += self.body.calls - before
        self.body_replays[rows] += self.body.calls - before
        if selected:
            dispatch.replays += self.body.calls - before
        self.pending_head = True
        # Warmup and first submission both run forward in Python. Subsequent
        # replays bypass Python, so credit only the launches seen at capture
        # and only after a successful submission of the same body.
        if not before and self.body.calls:
            self.captured = {
                name: getattr(bank.ordered, name) - prior
                for name, prior in kernel_counts.items()
                if getattr(bank.ordered, name, 0) != prior
            }
        elif before and self.body.calls > before:
            for name, delta in self.captured.items():
                setattr(bank.ordered, name, getattr(bank.ordered, name) + delta)
        self.failed = False
        return output

    def logits(self, target, hidden):
        if self.failed:
            raise RuntimeError("Nano graph failed, restart the engine")
        pending, self.pending_head = self.pending_head, False
        if (
            not pending
            or target.model.observer is not None
            or not decode_rows(hidden, self.max_rows)
            or len(hidden) != self.inputs.rows
            or self.owner != torch.cuda.current_stream(hidden.device)
            or self.identity[2] != address(target.lm_head.weight)
        ):
            return target._eager_logits(hidden)
        self.failed = True
        # Capture the same per-row FP32 projections as the ordered target.
        before = self.head.calls
        logits = self.head.run(target._eager_logits, hidden)
        self.head_captures += int(before == 0 and self.head.calls > 0)
        self.head_replays[len(hidden)] += self.head.calls - before
        self.failed = False
        return logits
