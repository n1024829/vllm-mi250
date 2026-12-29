"""MI210 four-slot finalist study. Install only inside a four-row graph body."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.finalist_model import Plan
from vllm_cdna2.models.mistral5_nano.kernel_search import CONTROL, EXPERTS
from vllm_cdna2.models.mistral5_nano.nano_full import require

# The four-row winner from job 11804 keeps the stock W1 tile and GDP geometry.
PLAN = Plan("c4-narrow", 4, "gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8")
STOCK = {c.op: c for c in CONTROL}
CALLS = dict(gdp=512, score=8, mix=8, w1=112, w2=112)


class Launch:
    """Check stock inputs before dispatch and compiler metadata before counting a call."""

    def __init__(self, kernel, name, candidate, counts):
        self.kernel = kernel
        self.name = name
        self.candidate = candidate
        self.counts = counts

    def __getitem__(self, grid):
        def run(*args, **options):
            op = self.name
            layout = {}
            if op == "expert":
                op = "w1" if args[7] == 10 else "w2"
                k, n, repeat = EXPERTS[op]
                require(
                    args[5:] == (k, n, repeat, 16, False)
                    and options.pop("STORAGE", None) == 0
                    and grid == (10, n // 16)
                    and args[3].shape == (1, 10),
                    "Expected serial row-major experts",
                )
                layout["STORAGE"] = 0
            elif op == "gdp":
                require(grid == (24, 4) and args[5] in range(4), "Unexpected GDP step")
            else:
                require(
                    op in ("score", "mix") and grid == (4, 16) and args[-1] == 128,
                    "Expected four short attention rows",
                )
            require(options == STOCK[op].options(), "Unexpected stock geometry or arithmetic")
            choice = PLAN.choice(op) if self.candidate else STOCK[op]
            launch_grid = grid
            if op in EXPERTS:
                launch_grid = (10, n // choice.tile)
                args = (*args[:8], choice.tile, False)
            compiled = self.kernel[launch_grid](*args, **layout, **choice.options())
            require(compiled.metadata.num_warps == choice.waves, "Wrong wave count")
            require(compiled.n_spills == 0, "Spills in four-row graph")
            self.counts[op] += 1
            return compiled

        return run


@contextmanager
def geometry(buf, *, candidate):
    """Observe exactly one four-row warm-up or capture and restore every kernel on exit."""
    from vllm_cdna2.models.mistral5_nano import ordered_attention, ordered_device, ordered_mx

    require(type(candidate) is bool and buf.shape == (4, 3072), "Expected one four-row graph")
    counts = Counter()
    with ExitStack() as stack:
        for module, name, op in (
            (ordered_device, "_step", "gdp"),
            (ordered_attention, "_score", "score"),
            (ordered_attention, "_mix", "mix"),
            (ordered_mx, "_expert_four", "expert"),
        ):
            launch = Launch(getattr(module, name), op, candidate, counts)
            stack.enter_context(patch.object(module, name, launch))
        yield counts
    require(counts == CALLS, "Incomplete four-row graph")
