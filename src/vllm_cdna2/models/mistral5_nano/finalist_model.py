"""M2.26 instance-local decode dispatch. Keep the screened sources byte-identical."""

from collections import Counter
from dataclasses import dataclass

from vllm_cdna2.models.mistral5_nano.kernel_search import CHOICES, EXPERTS
from vllm_cdna2.models.mistral5_nano.nano_full import require

# Cross-device winners from the M2.23 table. Both retain the original GDP path.
WIDE = "gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8"
NARROW = "gdp-w1/score-w8/mix-w4/w1-w1-b16/w2-w2-b8"
PLANS = {"c1": (1, WIDE), "c4-wide": (4, WIDE), "c4-narrow": (4, NARROW)}
FLAG = "VLLM_CDNA2_NANO_FINALIST"


@dataclass(frozen=True)
class Plan:
    name: str
    rows: int
    key: str

    def choice(self, op):
        return next(CHOICES[k] for k in self.key.split("/") if CHOICES[k].op == op)


def select(name, *, c4, graph, prefill, fusion):
    if name == "off":
        return None
    require(name in PLANS, "Unknown Nano finalist")
    rows, key = PLANS[name]
    require(
        c4 == (rows == 4) and graph and prefill and fusion == "off",
        "Finalist requires matching combined decode with writer fusion off",
    )
    return Plan(name, rows, key)


def expert(choice, x, w, s, ids, out, repeat, routing):
    """The same ten routes and packed banks as the ordered projector."""
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    k, n, rep = EXPERTS[choice.op]
    tile = choice.tile
    require(
        routing is None
        and repeat == rep
        and x.shape == (10 // repeat, k)
        and out.shape == (10, n)
        and ids.shape == (1, 10)
        and w.shape == (512, n, k // 2)
        and s.shape == (512, n, k // 32)
        and n % tile == 0
        and all(t.is_cuda and t.is_contiguous() for t in (x, w, s, ids, out)),
        "Expected serial ordered expert decode",
    )
    _expert_four[(10, n // tile)](x, w, s, ids, out, k, n, repeat, tile, **choice.options())


def sparse(plan, q, rows, live, lut):
    """Ordered FP8 expansion and softmax, changing only the two launch geometries."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    n, count = live.shape
    require(n == plan.rows and q.shape == (n, 16, 256), "Unexpected sparse scheduler rows")
    scale = rows[:, :, 512:].contiguous().view(torch.float32)
    values = lut[rows[:, :, :512].long()] * scale.repeat_interleave(128, -1)
    lengths = live.sum(1, dtype=torch.int32)
    score = torch.empty(n, 16, count, device=q.device, dtype=torch.float32)
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    _score[(n, 16)](q.contiguous(), values, score, lengths, count, **plan.choice("score").options())
    prob = vector_softmax(score, live)
    _mix[(n, 16)](prob, values, y, lengths, count, **plan.choice("mix").options())
    return y


class Dispatch:
    """Enabled only inside an admitted graph body, including its real warmup."""

    def __init__(self, plan):
        self.plan = plan
        self.active = False
        self.calls = Counter()
        self.warmups = self.captures = self.replays = 0

    def bind(self, forward):
        import torch

        def selected(buf):
            return self.forward(lambda: forward(buf), capture=torch.cuda.is_current_stream_capturing())

        return selected

    def forward(self, fn, *, capture):
        require(not self.active, "Nested Nano decode")
        self.active = True
        self.calls.clear()
        try:
            result = fn()
            rows = self.plan.rows
            require(
                self.calls == dict(gdp=32 * rows, score=8, mix=8, w1=28 * rows, w2=28 * rows),
                "Incomplete Nano finalist dispatch",
            )
            self.captures += int(capture)
            self.warmups += int(not capture)
            return result
        finally:
            self.active = False


def ordered(bank, plan):
    from vllm_cdna2.models.mistral5_nano.candidate import TOP, Ordered, gather

    class Selected(Ordered):
        def __init__(self):
            super().__init__(bank, prefill=True)
            self.finalist = Dispatch(plan)
            self.original = self.project
            self.project = self.projection

        def projection(self, x, w, s, ids, out, mode, *, repeat=1, routing=None):
            if not self.finalist.active or mode != "packed":
                return self.original(x, w, s, ids, out, mode, repeat=repeat, routing=routing)
            op = "w1" if repeat == 10 else "w2"
            expert(plan.choice(op), x, w, s, ids, out, repeat, routing)
            self.finalist.calls[op] += 1

        def window(self, w, a, x, conv, state):
            result = super().window(w, a, x, conv, state)
            if self.finalist.active:
                require(len(x) == 1, "Expected serial GDP decode")
                self.finalist.calls["gdp"] += 1
            return result

        def attend(self, pages, batch, q, kv, iq, key, weights):
            if not self.finalist.active:
                return super().attend(pages, batch, q, kv, iq, key, weights)
            require(not pages.draft and 1 < batch.maximum <= 4096, "Expected Nano target decode")
            pages.write(batch, key, kv)
            ids = pages.select(batch, iq, weights)
            count = min(TOP, 1 << (max(16, batch.maximum) - 1).bit_length())
            rows, live = gather(pages, batch, ids, 0, count)
            result = sparse(plan, q, rows, live, self.lut)
            self.finalist.calls.update(("score", "mix"))
            return result

    return Selected()
