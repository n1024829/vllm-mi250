# SPDX-License-Identifier: Apache-2.0
"""One ordered target pass. No residual tensors survive on the graph owner."""

from vllm_cdna2.models.mistral5_nano.layout import layers


def _steps():
    for i, kind, moe in layers():
        prefix = f"layers.{i}."
        if moe:
            yield prefix + "shortcut_moe_reader.read_logit", prefix + "shortcut_moe_pre_norm.weight"
        for name, enabled in (("attention", kind != "-"), ("ffn", moe or kind == "-")):
            if enabled:
                key = prefix + name + "_connection"
                yield key + ".reader.read_logit", prefix + name + "_norm.weight"
                yield key
    yield "wide_residual_readout.read_logit", "norm.weight"


_STEPS = tuple(_steps())


class ResidualChain:
    """Consume each fused read exactly once, including at the final readout."""

    def __init__(self, bank, *, rows=1):
        from vllm_cdna2.models.mistral5_nano.ordered_wide import wide

        if bank.tp != 1 or len(bank.ordered.reader) != 101 or len(bank.ordered.writer) != 72:
            raise RuntimeError("Unexpected Nano residual tables")
        if type(rows) is not int or rows not in (1, 2):
            raise RuntimeError("Unexpected Nano residual width")
        self.rows = rows
        self.bank = bank
        self.wide = wide
        self.pending = None
        self.reads = self.writes = self.pairs = 0

    def _reader(self, index):
        if index >= len(_STEPS) or isinstance(_STEPS[index], str):
            raise RuntimeError("Unexpected Nano residual read")
        logits, norm = _STEPS[index]
        return self.bank[logits], self.bank[norm]

    def wide_read(self, streams, logits, weight, eps):
        expected, norm = self._reader(self.reads + self.writes)
        if (
            streams.shape != (self.rows, 3, 3072)
            or eps != 1.0e-5
            or logits is not expected
            or weight is not norm
        ):
            raise RuntimeError("Wrong Nano residual reader")
        if self.pending is None:
            gain = self.bank.ordered.reader[logits.data_ptr()]
            _, normalized = self.wide(streams, gain, weight)
        else:
            written, normalized = self.pending
            if streams is not written:
                raise RuntimeError("Wrong Nano residual streams")
            self.pending = None
            self.pairs += 1
        self.reads += 1
        return normalized

    def wide_write(self, streams, update, bank, key, limit):
        index = self.reads + self.writes
        if (
            index >= len(_STEPS)
            or key != _STEPS[index]
            or bank is not self.bank
            or limit != 0.1
            or streams.shape != (self.rows, 3, 3072)
            or update.shape != (self.rows, 3072)
            or self.pending is not None
        ):
            raise RuntimeError("Wrong Nano residual writer")
        logits, norm = self._reader(index + 1)
        ordered = bank.ordered
        result, normalized = self.wide(
            streams, ordered.reader[logits.data_ptr()], norm, update=update, writer=ordered.writer[key]
        )
        evidence = getattr(ordered, "evidence", None)
        if evidence is not None:
            evidence.record_residual(key, result)
        self.pending = (result, normalized)
        self.writes += 1
        return result

    def finish(self):
        if self.pending is not None or (self.writes, self.reads, self.pairs) != (72, 101, 72):
            raise RuntimeError("Incomplete Nano residual chain")
        return self.writes, self.reads, self.pairs
