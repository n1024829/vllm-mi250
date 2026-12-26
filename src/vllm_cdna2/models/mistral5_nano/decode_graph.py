# SPDX-License-Identifier: Apache-2.0
"""Instance-local replay for single-row ordered target decode on an eager host."""

import torch

from vllm_cdna2.models.mistral5_nano import model
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.ordered_graph import Buffers, Replay, address
from vllm_cdna2.models.mistral5_nano.sparse import TOP


def capacity(lookup, rows=1):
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
                or prefilling.any().item()
                or len(meta.table) != rows
                or len(meta.ends) != rows
                or not 1 < meta.maximum <= min(4096, pool.p * meta.table.size(1))
                or not all(1 < end <= meta.maximum for end in meta.ends.tolist())
                or (maximum is not None and maximum != meta.maximum)
            ):
                return None
            if rows > 1:
                if (
                    meta.requests.tolist() != list(range(rows))
                    or len(set(meta.slots.tolist())) != rows
                    or min(meta.slots.tolist()) < 0
                ):
                    raise ValueError("Invalid multi-request write slots")
            maximum = meta.maximum
    # Keep short requests cheap, and avoid the indexer until sparse selection
    # is needed. Ordered attention uses live lengths for paired reductions.
    return next(width for width in (128, TOP, 4096) if maximum <= width)


def single_row(x):
    return x.shape == (1, 3072) and x.dtype == torch.bfloat16 and x.is_cuda


class DecodeGraph:
    """One serialized vLLM target, one resident body and one vocabulary graph."""

    def __init__(self, *, four=False):
        self.four = four
        self.rows = 1
        self.replay_count = 0
        self.failed = False
        self.pending_head = False
        self.inputs = self.body = self.head = None
        self.owner = self.identity = None
        self.after_step = None

    def invalidate(self):
        if self.owner is not None:
            # Don't release captured addresses until the last submission drains.
            self.owner.synchronize()
        self.inputs = self.body = self.head = None
        self.owner = self.identity = None
        self.after_step = None
        self.pending_head = False

    def __call__(self, target, x):
        if self.failed:
            raise RuntimeError("Nano graph failed, restart the engine")
        self.pending_head = False
        bank = target.model

        def eager():
            return model.target(bank, x, target.lookup, target.reduce)

        multi = self.four and x.shape == (4, 3072) and x.dtype == torch.bfloat16 and x.is_cuda
        eligible = (single_row(x) or multi) and bank.observer is None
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
        rows = 4 if multi else 1
        limit = capacity(current.__getitem__, rows)
        if limit is None:
            return eager()
        # Bank.load forbids weight reload. Pin the ordered tables and head too.
        identity = (bank, bank.ordered, address(target.lm_head.weight))
        if self.owner is not None and (self.identity != identity or rows != self.rows):
            self.invalidate()
        if self.owner is None:
            self.rows = rows
            self.owner = stream
            self.identity = identity
            self.head = Replay(warmup=True, rows=4) if multi else Replay(warmup=True)
        if self.inputs is None or self.inputs.limit != limit:
            # The vocabulary operation is independent of the attention width.
            if self.inputs is not None:
                self.owner.synchronize()
            self.inputs = Buffers(limit, rows=rows)
            self.body = Replay(warmup=True, rows=4) if multi else Replay(warmup=True)
        try:
            prepared = self.inputs.update(current.__getitem__)
        except ValueError:
            # Grouping, layout or backing storage changed, or no live slot.
            # No cache writes have been submitted yet.
            self.invalidate()
            return eager()

        def forward(buf):
            return model.target(bank, buf, prepared.__getitem__, target.reduce)

        fusion = getattr(bank.ordered, "fusion", None)
        experiments = getattr(bank.ordered, "experiments", None)
        selected = len(x) == 1 and (fusion is not None or experiments is not None)
        if selected:
            if experiments is not None:
                forward = experiments.bind(forward)
            if fusion is not None:
                forward = fusion.bind(forward)
        # Once warmup or replay begins, a failure can leave partial KV/GDP
        # writes. Never retry the same input eagerly, even on a clone failure.
        self.failed = True
        before = self.body.calls
        output = self.body.run(forward, x)
        delta = self.body.calls - before
        self.replay_count += delta
        if selected:
            if fusion is not None:
                fusion.note_replays(delta)
            if experiments is not None:
                experiments.note_replays(delta)
        self.pending_head = True
        self.failed = False
        hook = self.after_step
        if hook is not None:
            hook()
        return output

    def logits(self, target, hidden):
        if self.failed:
            raise RuntimeError("Nano graph failed, restart the engine")
        pending, self.pending_head = self.pending_head, False
        if (
            not pending
            or target.model.observer is not None
            or not (
                single_row(hidden)
                if self.rows == 1
                else hidden.shape == (4, 3072) and hidden.dtype == torch.bfloat16 and hidden.is_cuda
            )
            or self.owner != torch.cuda.current_stream(hidden.device)
            or self.identity[2] != address(target.lm_head.weight)
        ):
            return target._eager_logits(hidden)
        self.failed = True
        logits = self.head.run(target._eager_logits if self.rows == 4 else target._logits, hidden)
        self.failed = False
        return logits
