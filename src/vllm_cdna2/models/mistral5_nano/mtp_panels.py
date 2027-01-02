# SPDX-License-Identifier: Apache-2.0
"""Ordered narrow panels for a single depth-one verification graph."""

from vllm_cdna2.models.mistral5_nano.short_graph import NARROW_SITES, _panel_plan


class VerificationPanels:
    def __init__(self, *, residual=False):
        self.residual = residual
        self.residual_counts = None
        self.plan = tuple((name, shape) for name, shape in _panel_plan(True) if shape in NARROW_SITES)
        self.names = frozenset(name for name, _ in self.plan)
        self.calls = self.warmups = self.captures = self.replays = 0

    def forward(self, bank, fn, x):
        import torch

        if (
            getattr(bank, "mtp_panels", None) is not None
            or not bank.batch_mtp_gdp
            or len(x) != 2
            or not bank.serial_projections
        ):
            raise RuntimeError("Unexpected Nano verification panel binding")
        self.calls = 0
        self.residual_counts = None
        bank.mtp_panels = self
        try:
            result = fn(x)
            if self.calls != len(self.plan):
                raise RuntimeError("Incomplete Nano verification panel dispatch")
            if self.residual and self.residual_counts != (72, 101, 72):
                raise RuntimeError("Incomplete Nano verification residual dispatch")
            if torch.cuda.is_current_stream_capturing():
                self.captures += 1
            else:
                self.warmups += 1
            return result
        finally:
            bank.mtp_panels = None

    def projector(self, name, weight):
        if self.calls >= len(self.plan) or self.plan[self.calls] != (name, tuple(weight.shape)):
            raise RuntimeError("Unexpected Nano verification panel order")
        return self._project

    def _project(self, x, weight, scales, ids, out, mode):
        from vllm_cdna2.models.mistral5_nano.parallel_panels import launch_verification

        if ids is not scales or out.dtype != x.dtype:
            raise RuntimeError("Unexpected Nano verification panel operands")
        parts, fold = launch_verification(x, weight, scales, out, mode=mode)
        if parts.n_spills or fold.n_spills:
            raise RuntimeError("Nano verification panel spilled")
        self.calls += 1
