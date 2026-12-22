# SPDX-License-Identifier: Apache-2.0
"""Instance-local replay for single-row ordered target decode on an eager host."""

import torch

from vllm_cdna2.models.mistral5_nano import model
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.ordered_graph import Buffers, Replay, address
from vllm_cdna2.models.mistral5_nano.sparse import TOP

KERNEL_COUNTS = ("conv_count", "rms_count", "wave64_count", "softmax_count")


def capacity(lookup):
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
            if meta.num_prefills or meta.num_decodes != 1 or meta.non_spec_state_indices_tensor is None:
                return None
        else:
            prefilling = meta.is_prefilling
            if (
                prefilling is None
                or prefilling.shape != (1,)
                or prefilling.item()
                or len(meta.table) != 1
                or len(meta.ends) != 1
                or not 1 < meta.ends.item() <= meta.maximum <= min(4096, pool.p * meta.table.size(1))
                or (maximum is not None and maximum != meta.maximum)
            ):
                return None
            maximum = meta.maximum
    # Keep short requests cheap, and avoid the indexer until sparse selection
    # is needed. Ordered attention uses live lengths for paired reductions.
    return next(width for width in (128, TOP, 4096) if maximum <= width)


def single_row(x):
    return x.shape == (1, 3072) and x.dtype == torch.bfloat16 and x.is_cuda


class DecodeGraph:
    """One serialized vLLM target, one resident body and one vocabulary graph."""

    def __init__(self):
        self.replay_count = 0
        self.failed = False
        self.pending_head = False
        self.inputs = self.body = self.head = None
        self.owner = self.identity = None

    def invalidate(self):
        if self.owner is not None:
            # Don't release captured addresses until the last submission drains.
            self.owner.synchronize()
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

        eligible = single_row(x) and bank.observer is None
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
        limit = capacity(current.__getitem__)
        if limit is None:
            return eager()
        # Bank.load forbids weight reload. Pin the ordered tables and head too.
        identity = (bank, bank.ordered, address(target.lm_head.weight))
        if self.owner is not None and self.identity != identity:
            self.invalidate()
        if self.owner is None:
            self.owner = stream
            self.identity = identity
            self.head = Replay(warmup=True)
        if self.inputs is None or self.inputs.limit != limit:
            # The vocabulary operation is independent of the attention width.
            if self.inputs is not None:
                self.owner.synchronize()
            self.inputs = Buffers(limit)
            self.body = Replay(warmup=True)
            self.captured = {}
        try:
            prepared = self.inputs.update(current.__getitem__)
        except ValueError:
            # Grouping, layout or backing storage changed, or no live slot.
            # No cache writes have been submitted yet.
            self.invalidate()
            return eager()

        def forward(buf):
            return model.target(bank, buf, prepared.__getitem__, target.reduce)

        # Once warmup or replay begins, a failure can leave partial KV/GDP
        # writes. Never retry the same input eagerly, even on a clone failure.
        self.failed = True
        before = self.body.calls
        if not before:
            kernel_counts = {name: getattr(bank.ordered, name, 0) for name in KERNEL_COUNTS}
        output = self.body.run(forward, x)
        self.replay_count += self.body.calls - before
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
            or not single_row(hidden)
            or self.owner != torch.cuda.current_stream(hidden.device)
            or self.identity[2] != address(target.lm_head.weight)
        ):
            return target._eager_logits(hidden)
        self.failed = True
        logits = self.head.run(target._logits, hidden)
        self.failed = False
        return logits
