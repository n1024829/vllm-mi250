"""M2.26 C1 finalist dispatch for the ordered Nano full model.

The initial qualification uses one live target request, eager ordered decode,
speculation off and graph replay off. The launch geometry changes without
repacking weights, changing arithmetic or touching prefill/sparse-kernel code.
"""

import os
from collections import Counter
from dataclasses import dataclass

from vllm_cdna2.models.mistral5_nano.kernel_search import CHOICES, EXPERTS
from vllm_cdna2.models.mistral5_nano.nano_full import require

# Cross-device C1 winner from the M2.23 component screen. GDP remains on the
# existing one-wave recurrence.
WIDE = "gdp-w1/score-w8/mix-w4/w1-w2-b32/w2-w2-b8"
PLANS = {"c1": (1, WIDE)}
C4_PLANS = ("c4", "c4-wide", "c4-narrow")
FLAG = "VLLM_CDNA2_NANO_FINALIST"
OFF = "off"

FUSION_FLAGS = ("VLLM_CDNA2_NANO_CONV_SILU", "VLLM_CDNA2_NANO_GATED_RMS")
LAYOUT_FLAGS = (
    "VLLM_CDNA2_NANO_PETIT_W1",
    "VLLM_CDNA2_NANO_PETIT_W2",
    "VLLM_CDNA2_NANO_SINGLE",
    "VLLM_CDNA2_NANO_EXPERT_TILE",
    "VLLM_CDNA2_NANO_EXPERT_REUSE",
)
ARITHMETIC_FLAGS = ("VLLM_CDNA2_NANO_MXFP4_FP16", "VLLM_CDNA2_NANO_MXFP4_INT8")
EXPERIMENT_FLAGS = (
    "VLLM_CDNA2_NANO_STACK_GDP",
    "VLLM_CDNA2_NANO_FUSED_ROUTER",
    "VLLM_CDNA2_NANO_FUSED_WRITER",
    "VLLM_CDNA2_NANO_OVERLAP_EXPERTS",
    "VLLM_CDNA2_NANO_MXFP4_STREAM",
)
C4_FLAGS = ("VLLM_CDNA2_NANO_C4", "VLLM_CDNA2_NANO_C4_EAGER", "VLLM_CDNA2_NANO_C4_GRAPH")
KERNELS = ("gdp", "score", "mix", "w1", "w2")


@dataclass(frozen=True)
class Plan:
    name: str
    rows: int
    key: str

    def choice(self, op):
        return next(CHOICES[k] for k in self.key.split("/") if CHOICES[k].op == op)


def expected_calls(plan):
    rows = plan.rows
    return {"gdp": 32 * rows, "score": 8, "mix": 8, "w1": 28 * rows, "w2": 28 * rows}


def _zero(env, name, reason):
    value = env.get(name, "0")
    require(value in ("0", "1"), f"Expected {name}=0 or 1")
    require(value == "0", f"Nano finalist {reason}: {name} is enabled")


def conflicts(env):
    """Fail closed on independent switches that change the ordered control."""
    for name in FUSION_FLAGS:
        _zero(env, name, "conflicts with decode fusion")
    for name in ARITHMETIC_FLAGS:
        _zero(env, name, "conflicts with expert arithmetic")
    for name in EXPERIMENT_FLAGS[:4]:
        _zero(env, name, "conflicts with unmerged decode experiments (#64)")
    _zero(env, EXPERIMENT_FLAGS[4], "conflicts with the MXFP4 streaming path (#68)")
    for name in C4_FLAGS:
        _zero(env, name, "conflicts with four-request admission (#69)")
    for name in LAYOUT_FLAGS:
        value = env.get(name)
        if name == "VLLM_CDNA2_NANO_SINGLE":
            require(
                value is None, "Nano finalist requires default row-major layout: unset VLLM_CDNA2_NANO_SINGLE"
            )
        elif name in ("VLLM_CDNA2_NANO_PETIT_W1", "VLLM_CDNA2_NANO_PETIT_W2"):
            value = "0" if value is None else value
            require(
                value in ("0", "8", "16", "32"),
                f"Expected {name}=0, 8, 16 or 32",
            )
            require(value == "0", f"Nano finalist requires row-major experts: {name}={value}")
        elif name == "VLLM_CDNA2_NANO_EXPERT_TILE":
            value = "16" if value is None else value
            require(value in ("8", "16", "32"), f"Expected {name}=8, 16 or 32")
            require(value == "16", f"Nano finalist requires default expert tile: {name}={value}")
        else:
            value = "0" if value is None else value
            require(value in ("0", "1"), f"Expected {name}=0 or 1")
            require(value == "0", f"Nano finalist requires expert reuse off: {name}={value}")


def select(
    name,
    *,
    candidate,
    draft=False,
    tp=1,
    spec=0,
    graph="0",
    prefill=False,
    tiles=(0, 0),
    single=None,
    tile=16,
    reuse=False,
    fusion=(False, False),
    env=None,
):
    """Admit only M2.26 C1 in the ordered full model with graph replay off."""
    if name == OFF:
        return None
    if name in C4_PLANS:
        raise ValueError(
            f"Nano {name} finalist requires #69 four-request support; C4 admission is not enabled"
        )
    require(name in PLANS, f"Unknown Nano finalist plan: {name}")
    require(candidate, "Nano finalist requires the ordered VLLM_CDNA2_NANO_4K=1 target")
    require(not draft, "Nano finalist is target-only and has no draft path")
    require(tp == 1, "Nano finalist requires TP1")
    require(spec == 0, "Nano finalist requires speculation off (num_speculative_tokens=0)")
    require(
        graph == "0",
        "Nano finalist requires VLLM_CDNA2_NANO_GRAPH_4K=0 (ordered eager full model, graph replay off)",
    )
    require(type(prefill) is bool, "Expected boolean prefill setting")
    require(not any(fusion), "Nano finalist conflicts with Nano decode fusion flags")
    require(
        tiles == (0, 0) and single is None and tile == 16 and not reuse,
        "Nano finalist requires default row-major Petit, single and expert layout",
    )
    conflicts(os.environ if env is None else env)
    rows, key = PLANS[name]
    return Plan(name, rows, key)


def expert(choice, x, w, s, ids, out, repeat, routing):
    """Launch the ten serial routes with the fixed ordered four-way sum."""
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    require(choice.op in ("w1", "w2"), "Expected a packed expert projection")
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
    """Ordered FP8 expansion and softmax with only the two launch geometries changed."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    n, count = live.shape
    require(
        n == plan.rows
        and q.shape == (n, 16, 256)
        and rows.shape == (n, count, 528)
        and rows.dtype == torch.uint8
        and live.dtype == torch.bool
        and lut.shape == (256,),
        "Unexpected sparse scheduler rows",
    )
    scale = rows[:, :, 512:].contiguous().view(torch.float32)
    values = lut[rows[:, :, :512].long()] * scale.repeat_interleave(128, -1)
    lengths = live.sum(1, dtype=torch.int32)
    score = torch.empty(n, 16, count, device=q.device, dtype=torch.float32)
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    _score[(n, 16)](q.contiguous(), values, score, lengths, count, **plan.choice("score").options())
    prob = vector_softmax(score, live)
    _mix[(n, 16)](prob, values, y, lengths, count, **plan.choice("mix").options())
    return y


def metadata_eligible(target, plan, context=None):
    """Require one live serial target decode metadata row; no prefill or partial batch."""
    if plan.rows != 1:
        return False
    if context is None:
        from vllm.forward_context import get_forward_context

        context = get_forward_context()
    from vllm_cdna2.models.mistral5_nano.layout import layers

    metas = getattr(context, "attn_metadata", None)
    names = getattr(target, "names", None)
    if not isinstance(metas, dict) or not isinstance(names, dict):
        return False
    maximum = None
    seen = set()
    for i, kind, _ in layers():
        if kind == "-":
            continue
        meta = metas.get(names.get(i))
        if meta is None:
            return False
        if (kind, id(meta)) in seen:
            continue
        seen.add((kind, id(meta)))
        if kind == "M":
            if getattr(meta, "num_prefills", None) != 0 or getattr(meta, "num_decodes", None) != 1:
                return False
            state = getattr(meta, "non_spec_state_indices_tensor", None)
            if state is None or getattr(state, "shape", None) != (1,):
                return False
            if getattr(meta, "spec_state_indices_tensor", None) is not None:
                return False
            offsets = getattr(meta, "non_spec_query_start_loc", None)
            if offsets is not None and getattr(offsets, "shape", None) != (2,):
                return False
            token = getattr(meta, "non_spec_token_indx", None)
            if token is not None and getattr(token, "shape", None) != (1,):
                return False
            initial = getattr(meta, "has_initial_state", None)
            if initial is not None and getattr(initial, "shape", None) != (1,):
                return False
        else:
            prefilling = getattr(meta, "is_prefilling", None)
            if prefilling is None or getattr(prefilling, "shape", None) != (1,):
                return False
            if bool(prefilling.item()):
                return False
            table = getattr(meta, "table", None)
            ends = getattr(meta, "ends", None)
            slots = getattr(meta, "slots", None)
            requests = getattr(meta, "requests", None)
            if (
                table is None
                or getattr(table, "ndim", None) != 2
                or len(table) != 1
                or ends is None
                or getattr(ends, "shape", None) != (1,)
                or slots is None
                or getattr(slots, "shape", None) != (1,)
                or requests is None
                or getattr(requests, "shape", None) != (1,)
            ):
                return False
            bound = getattr(meta, "maximum", None)
            if type(bound) is not int or not (1 < int(ends.item()) <= bound <= 4096):
                return False
            if maximum is not None and maximum != bound:
                return False
            maximum = bound
    return maximum is not None


def eligible(target, x, plan):
    """Require one live ordered target decode step without prefill or observer."""
    if plan.rows != 1:
        return False
    import torch

    if not isinstance(x, torch.Tensor) or x.shape != (1, 3072) or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    if getattr(target, "decode_graph", None) is not None:
        return False
    model = getattr(target, "model", None)
    if model is None or getattr(model, "observer", None) is not None:
        return False
    return metadata_eligible(target, plan)


class Dispatch:
    """Bounded full-model decode dispatch; enabled only around eligible forwards."""

    def __init__(self, plan):
        if plan.name != "c1" or plan.rows != 1:
            raise ValueError("Only the C1 finalist plan is admitted")
        self.plan = plan
        self._active = False
        self._failed = False
        self._calls = Counter()
        self._steps = 0
        self._last = None

    @property
    def active(self):
        return self._active

    @property
    def failed(self):
        return self._failed

    @property
    def steps(self):
        return self._steps

    @property
    def calls(self):
        return {name: self._calls.get(name, 0) for name in KERNELS}

    def expected(self):
        return expected_calls(self.plan)

    def note(self, kernel):
        if not self._active:
            raise RuntimeError("Nano finalist kernel called outside its decode dispatch")
        if kernel not in KERNELS:
            raise ValueError(f"Unexpected Nano finalist kernel: {kernel}")
        self._calls[kernel] += 1

    def forward(self, fn, *, capture=False):
        if capture is not False:
            raise ValueError("Nano finalist C1 requires eager decode with graph replay off")
        if self._failed:
            raise RuntimeError("Nano finalist dispatch failed, restart the engine")
        if self._active:
            raise ValueError("Nested Nano finalist dispatch")
        self._active = True
        self._calls.clear()
        try:
            result = fn()
            actual = self.calls
            expected = self.expected()
            if actual != expected or set(actual) != set(KERNELS):
                raise ValueError(f"Incomplete Nano finalist dispatch: {actual} != {expected}")
            self._steps += 1
            self._last = dict(actual)
            return result
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False

    def run(self, target, x, fn):
        if self._failed:
            raise RuntimeError("Nano finalist dispatch failed, restart the engine")
        if not eligible(target, x, self.plan):
            return fn()
        return self.forward(fn, capture=False)

    def receipt(self):
        calls = dict(self._last) if self._last is not None else dict.fromkeys(KERNELS, 0)
        return dict(
            plan=self.plan.name,
            rows=self.plan.rows,
            key=self.plan.key,
            expected=self.expected(),
            steps=self._steps,
            calls=calls,
            active=self._active,
            failed=self._failed,
        )


def ordered(bank, plan, *, prefill=False):
    from vllm_cdna2.models.mistral5_nano.candidate import Ordered

    class Selected(Ordered):
        def __init__(self):
            super().__init__(bank, prefill=prefill)
            self.finalist = Dispatch(plan)
            self.original = self.project
            self.project = self.projection

        def projection(self, x, w, s, ids, out, mode, *, repeat=1, routing=None):
            if not self.finalist.active or mode != "packed":
                return self.original(x, w, s, ids, out, mode, repeat=repeat, routing=routing)
            require(routing is None and repeat in (1, 10), "Unexpected Nano finalist expert projection")
            op = "w1" if repeat == 10 else "w2"
            expert(self.finalist.plan.choice(op), x, w, s, ids, out, repeat, routing)
            self.finalist.note(op)

        def window(self, w, a, x, conv, state):
            if self.finalist.active:
                require(len(x) == 1, "Expected serial GDP decode")
            result = super().window(w, a, x, conv, state)
            if self.finalist.active:
                self.finalist.note("gdp")
            return result

        def attend(self, pages, batch, q, kv, iq, key, weights):
            if not self.finalist.active:
                return super().attend(pages, batch, q, kv, iq, key, weights)
            from vllm_cdna2.models.mistral5_nano.candidate import TOP, gather

            require(not pages.draft and 1 < batch.maximum <= 4096, "Expected Nano target decode")
            pages.write(batch, key, kv)
            ids = pages.select(batch, iq, weights)
            count = min(TOP, 1 << (max(16, batch.maximum) - 1).bit_length())
            rows, live = gather(pages, batch, ids, 0, count)
            result = sparse(self.finalist.plan, q, rows, live, self.lut)
            self.finalist.note("score")
            self.finalist.note("mix")
            return result

    return Selected()
