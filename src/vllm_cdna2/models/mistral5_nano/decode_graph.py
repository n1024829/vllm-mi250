# SPDX-License-Identifier: Apache-2.0
"""Instance-local replay for ordered target decode and bounded verification on an eager host."""

from functools import partial

import torch

from vllm_cdna2.models.mistral5_nano import model
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.ordered_graph import (
    Buffers,
    Replay,
    address,
    live,
    validation_reader,
)
from vllm_cdna2.models.mistral5_nano.sparse import TOP


def capacity(lookup, rows=1, *, medium=False, read=live, zero=False):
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
            if rows == 4:
                if meta.num_prefills or meta.num_decodes != 4 or meta.non_spec_state_indices_tensor is None:
                    return None
            elif rows > 1 or zero:
                if meta.num_prefills or meta.spec_state_indices_tensor is None:
                    return None
            elif meta.num_prefills or meta.num_decodes != 1 or meta.non_spec_state_indices_tensor is None:
                return None
        else:
            prefilling = meta.is_prefilling
            if rows == 4:
                if (
                    prefilling is None
                    or prefilling.shape != (4,)
                    or prefilling.any().item()
                    or len(meta.table) != 4
                    or len(meta.ends) != 4
                    or not 1 < meta.maximum <= min(4096, pool.p * meta.table.size(1))
                    or not all(1 < end <= meta.maximum for end in meta.ends.tolist())
                    or (maximum is not None and maximum != meta.maximum)
                ):
                    return None
                slots = meta.slots.tolist()
                if (
                    meta.requests.tolist() != list(range(4))
                    or len(slots) != 4
                    or len(set(slots)) != 4
                    or min(slots) < 0
                ):
                    raise ValueError("Invalid multi-request write slots")
                maximum = meta.maximum
                continue
            if (
                prefilling is None
                or prefilling.shape != (1,)
                or read(prefilling).item()
                or len(meta.table) != 1
                or len(meta.ends) != rows
                or not 1 < read(meta.ends)[0].item() <= meta.maximum - rows + 1
                or meta.maximum > min(4096, pool.p * meta.table.size(1))
                or (
                    rows > 1
                    and (
                        read(meta.ends).tolist()
                        != list(range(read(meta.ends)[0].item(), read(meta.ends)[0].item() + rows))
                        or read(meta.requests).tolist() != [0] * rows
                    )
                )
                or (maximum is not None and maximum != meta.maximum)
            ):
                return None
            maximum = meta.maximum
    # Keep short requests cheap, and avoid the indexer until sparse selection
    # is needed. Ordered attention uses live lengths for paired reductions.
    widths = (128, 512, TOP, 4096) if medium else (128, TOP, 4096)
    return next(width for width in widths if maximum <= width)


def single_row(x):
    return x.shape == (1, 3072) and x.dtype == torch.bfloat16 and x.is_cuda


class VerificationReads:
    """Bind the two-row projections only while building a validated verifier graph."""

    def __init__(self):
        self.windows = tuple(f"layers.{i}.attention." for i, kind, _ in layers() if kind == "M")
        self.calls = self.warmups = self.captures = 0

    def run(self, bank, forward, x):
        tables = bank.ordered
        if not bank.batch_mtp_gdp or getattr(tables, "verification_reads", None) is not None:
            raise RuntimeError("Invalid shared Nano verification binding")
        self.calls = 0
        tables.verification_reads = self
        try:
            result = forward(x)
            if self.calls != len(self.windows):
                raise RuntimeError("Incomplete shared Nano verification dispatch")
            if torch.cuda.is_current_stream_capturing():
                self.captures += 1
            else:
                self.warmups += 1
            return result
        finally:
            tables.verification_reads = None

    def project(self, bank, prefix, x):
        if self.calls >= len(self.windows) or prefix != self.windows[self.calls]:
            raise RuntimeError("Unexpected shared Nano verification layer")
        from vllm_cdna2.models.mistral5_nano.verify_gdp import project

        names = ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")
        result = project(x, [bank[prefix + name + ".weight"] for name in names], 32)
        self.calls += 1
        return result


class DecodeGraph:
    """One serialized vLLM target, one resident body and one vocabulary graph."""

    def __init__(
        self, *, verify=False, medium=False, batch_reads=False, zero=False, four=False, shared_gdp=False
    ):
        if shared_gdp and (verify != 1 or zero or four):
            raise ValueError("Shared Nano GDP requires a two-row verifier")
        self.verification_reads = VerificationReads() if shared_gdp else None
        if four and (verify or zero):
            raise ValueError("Four-slot replay requires target only")
        self.four = four
        self.zero = zero
        self.batch_reads = batch_reads
        if medium and verify:
            raise ValueError("Medium bucket requires target only")
        self.medium = medium
        if verify not in (0, 1, 2):
            raise ValueError("Unsupported verification depth")
        self.rows = int(verify) + 1
        self.replay_count = 0
        self.failed = False
        self.pending_head = False
        self.inputs = self.body = self.head = None
        self.owner = self.identity = None
        self.after_step = None

    def eligible_shape(self, x):
        if self.rows == 1:
            return single_row(x)
        return x.shape == (self.rows, 3072) and x.dtype == torch.bfloat16 and x.is_cuda

    def new_replay(self):
        return Replay(warmup=True, rows=self.rows) if self.rows > 1 else Replay(warmup=True)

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
        pending = self.pending_head
        self.pending_head = False
        bank = target.model
        short = getattr(target, "short_graph", None)

        def eager():
            return model.target(bank, x, target.lookup, target.reduce)

        rows = self.rows
        if self.four:
            rows = 1 if single_row(x) else 4
            eligible = rows == 1 or (x.shape == (4, 3072) and x.dtype == torch.bfloat16 and x.is_cuda)
        else:
            eligible = self.eligible_shape(x)
        eligible = eligible and bank.observer is None
        if not eligible and self.owner is None:
            return eager()
        stream = torch.cuda.current_stream(x.device)
        if self.owner is not None and self.owner != stream:
            self.invalidate()
        if not eligible:
            if short is not None and not pending:
                result = short.prompt(self, target, x)
                if result is not None:
                    return result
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
        read = validation_reader(current, rows) if self.batch_reads and rows != 4 else live
        limit = capacity(current.__getitem__, rows, medium=self.medium, read=read, zero=self.zero)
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
            self.head = self.new_replay()
        if self.inputs is None or self.inputs.limit != limit:
            # The vocabulary operation is independent of the attention width.
            if self.inputs is not None:
                self.owner.synchronize()
            self.inputs = Buffers(limit, rows=self.rows, zero=self.zero)
            self.body = self.new_replay()
        try:
            prepared = self.inputs.update(current.__getitem__, read)
        except ValueError:
            # Grouping, layout or backing storage changed, or no live slot.
            # No cache writes have been submitted yet.
            self.invalidate()
            return eager()

        def forward(buf):
            return model.target(bank, buf, prepared.__getitem__, target.reduce)

        if self.verification_reads is not None:
            forward = partial(self.verification_reads.run, bank, forward)

        fusion = getattr(bank.ordered, "fusion", None)
        experiments = getattr(bank.ordered, "experiments", None)
        selected = len(x) == 1 and (fusion is not None or experiments is not None)
        grouped = short is not None and selected and limit == 128
        if grouped:
            if getattr(bank.ordered, "short_graph", None) is not short or not (experiments and fusion):
                raise RuntimeError("Missing Nano short graph bindings")
            forward = short.bind(forward)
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
        if grouped:
            short.replays += delta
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
            or not self.eligible_shape(hidden)
            or self.owner != torch.cuda.current_stream(hidden.device)
            or self.identity[2] != address(target.lm_head.weight)
        ):
            return target._eager_logits(hidden)
        self.failed = True
        logits = self.head.run(target._eager_logits if self.rows == 4 else target._logits, hidden)
        self.failed = False
        return logits
