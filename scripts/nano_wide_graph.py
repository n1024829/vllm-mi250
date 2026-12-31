"""Experimental ordered Nano wide reads, scoped to a single diagnostic graph."""

from collections import Counter
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.nano_full import require


def next_readers():
    """Pair each writer with just the first consumer of its new three streams."""
    result = {}
    pending = None
    for i, kind, moe in layers():
        prefix = f"layers.{i}."
        if moe and pending:
            result[pending] = (
                prefix + "shortcut_moe_reader.read_logit",
                prefix + "shortcut_moe_pre_norm.weight",
            )
            pending = None
        for role, enabled in (("attention", kind != "-"), ("ffn", moe or kind == "-")):
            if enabled:
                key = prefix + role + "_connection"
                if pending:
                    result[pending] = (key + ".reader.read_logit", prefix + role + "_norm.weight")
                pending = key
    result[pending] = ("wide_residual_readout.read_logit", "norm.weight")
    return result


class WideGraph:
    """Wrap one decode body with the convolution and gated RMS pair held fixed."""

    active = False
    router = False

    def __init__(self, bank, mode, *, rows=1):
        require(type(rows) is int and rows in (1, 4), "Expected one or four graph rows")
        self.rows = rows
        require(mode in ("original", "write-read"), "Unexpected wide experiment")
        require(bank.tp == 1 and len(bank.ordered.reader) == 101, "Expected the Nano TP1 reader bank")
        self.bank = bank
        self.mode = mode
        self.links = next_readers()
        require(
            len(self.links) == 72 and self.links.keys() == bank.ordered.writer.keys(), "Wrong writer bank"
        )
        self.warmups = self.captures = self.replays = 0
        self.counts = Counter()

    def bind(self, forward):
        import torch

        from vllm_cdna2.models.mistral5_nano.ordered_wide import wide

        ordered = self.bank.ordered
        original_read = ordered.wide_read
        original_write = ordered.wide_write

        def run(buf):
            require(buf.shape == (self.rows, 3072), "Unexpected graph shape")
            capturing = torch.cuda.is_current_stream_capturing()
            pending = None
            self.counts.clear()

            def read(streams, logits, weight, eps):
                nonlocal pending
                require(streams.shape == (self.rows, 3, 3072) and eps == 1.0e-5, "Unexpected residual read")
                if pending is not None:
                    written, expected, norm, normalized = pending
                    require(written is streams and logits is expected and weight is norm, "Wrong next reader")
                    pending = None
                    self.counts["consumed"] += 1
                    return normalized
                self.counts["read"] += 1
                if self.mode == "original":
                    return original_read(streams, logits, weight, eps)
                return wide(streams, ordered.reader[logits.data_ptr()], weight)[1]

            def write(streams, update, bank, key, limit):
                nonlocal pending
                require(
                    bank is self.bank
                    and pending is None
                    and limit == 0.1
                    and streams.shape == (self.rows, 3, 3072)
                    and update.shape == (self.rows, 3072),
                    "Unexpected residual writer",
                )
                self.counts["write"] += 1
                if self.mode != "write-read":
                    return original_write(streams, update, bank, key, limit)
                reader, weight = self.links[key]
                logits, norm = bank[reader], bank[weight]
                result, normalized = wide(
                    streams,
                    ordered.reader[logits.data_ptr()],
                    norm,
                    update=update,
                    writer=ordered.writer[key],
                )
                evidence = getattr(ordered, "evidence", None)
                if evidence is not None:
                    evidence.record_residual(key, result)
                pending = (result, logits, norm, normalized)
                return result

            with patch.object(ordered, "wide_read", read), patch.object(ordered, "wide_write", write):
                out = forward(buf)
            used = 72 if self.mode == "write-read" else 0
            require(
                pending is None
                and self.counts["write"] == 72
                and self.counts["consumed"] == used
                and self.counts["read"] == 101 - used,
                "Incomplete residual path",
            )
            self.warmups += int(not capturing)
            self.captures += int(capturing)
            return out

        return run

    def note_replays(self, count):
        require(count in (0, 1) and (count == 0 or self.captures > 0), "Replay without capture")
        self.replays += count
