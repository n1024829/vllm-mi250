"""One-worker C1 diagnostic. Change launch geometry only inside an ordered graph body."""

from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano import finalist_model as finalist
from vllm_cdna2.models.mistral5_nano.kernel_search import CONTROL, EXPERTS
from vllm_cdna2.models.mistral5_nano.nano_full import require

PLAN = finalist.Plan("c1", *finalist.PLANS["c1"])
BASELINE = {choice.op: choice for choice in CONTROL}


class Launch:
    """Check the existing grid and constants before applying the fixed C1 choice."""

    def __init__(self, kernel, name, candidate, counts):
        self.kernel = kernel
        self.name = name
        self.candidate = candidate
        self.counts = counts

    def __getitem__(self, grid):
        def run(*args, **options):
            op = self.name
            layout = {}
            shape = grid
            if op == "expert":
                op = "w1" if args[7] == 10 else "w2"
                k, n, repeat = EXPERTS[op]
                require(
                    args[5:] == (k, n, repeat, 16, False)
                    and options.pop("STORAGE", None) == 0
                    and grid == (10, n // 16)
                    and args[3].shape == (1, 10),
                    "Expected one row of ten untiled expert routes",
                )
                width = PLAN.choice(op).tile if self.candidate else 16
                shape = (10, n // width)
                args = (*args[:8], width, False)
                layout["STORAGE"] = 0
            elif op == "gdp":
                require(grid == (24, 4) and args[5] in range(4), "Unexpected GDP update")
            else:
                require(grid == (1, 16) and args[-1] in (128, 2048), "Unexpected attention geometry")
            require(options == BASELINE[op].options(), "Unexpected control arithmetic or waves")
            choice = PLAN.choice(op) if self.candidate else BASELINE[op]
            result = self.kernel[shape](*args, **layout, **choice.options())
            self.counts[op] += 1
            return result

        return run


class Geometry:
    """Attach to an isolated DecodeGraph through its experiment hook, with no global flags."""

    router = False
    active = False

    def __init__(self, *, candidate):
        require(type(candidate) is bool, "Expected explicit control or C1 geometry")
        self.candidate = candidate
        self.warmups = self.captures = self.replays = 0
        self.counts = Counter()

    def bind(self, forward):
        import torch

        from vllm_cdna2.models.mistral5_nano import ordered_attention, ordered_device, ordered_mx

        def run(buf):
            require(buf.shape == (1, 3072), "Expected one ordered decode row")
            capturing = torch.cuda.is_current_stream_capturing()
            self.counts.clear()
            with ExitStack() as stack:
                for module, name, op in (
                    (ordered_device, "_step", "gdp"),
                    (ordered_attention, "_score", "score"),
                    (ordered_attention, "_mix", "mix"),
                    (ordered_mx, "_expert_four", "expert"),
                ):
                    launch = Launch(getattr(module, name), op, self.candidate, self.counts)
                    stack.enter_context(patch.object(module, name, launch))
                output = forward(buf)
            # GDP makes three state updates and one readout per recurrent layer.
            require(self.counts == dict(gdp=128, score=8, mix=8, w1=28, w2=28), "Incomplete graph")
            self.warmups += int(not capturing)
            self.captures += int(capturing)
            return output

        return run

    def note_replays(self, count):
        require(count in (0, 1) and (count == 0 or self.captures > 0), "Replay without capture")
        self.replays += count
